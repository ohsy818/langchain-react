from anthropic._decoders import jsonl
import json
import uuid

from a2a.helpers import (
    new_task,
    new_text_artifact_update_event,
    new_text_message,
    new_text_status_update_event,
)
from a2a.types import Role, TaskState
from google.protobuf.json_format import ParseDict

from agent import build_agent
from tools import _current_tenant_id


def _extract_json_text(text: str) -> str:
    import re
    stripped = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if match:
        stripped = match.group(1).strip()
    try:
        return json.dumps(json.loads(stripped), ensure_ascii=False)
    except Exception:
        return stripped


class LangchainReactExecutor:
    def __init__(self, graph):
        self._graph = graph

    @classmethod
    async def create(cls, extra_tools: list = None) -> "LangchainReactExecutor":
        graph = build_agent(extra_tools=extra_tools)
        return cls(graph)

    async def execute(self, context, event_queue):
        task_id = str(context.task_id)
        context_id = str(context.context_id)
        extras = (context.get_context_data() or {}).get("extras", {})
        row = (context.get_context_data() or {}).get("row", {})
        tenant_id = str(row.get("tenant_id") or extras.get("tenant_id") or "").strip()
        _current_tenant_id.set(tenant_id)
        streamer = extras.get("streamer")

        user_message = (
            getattr(context, "message", None)
            or getattr(context, "input", None)
            or ""
        )

        sources = extras.get("sources", {})
        if sources:
            source_lines = []
            for s in (sources if isinstance(sources, list) else []):
                file_name = s.get("file_name", "")
                file_id = s.get("file_id", "")
                file_path = s.get("file_path", "")
                line = file_name
                if file_id:
                    line += f"\n[file_id]: {file_id}"
                if file_path:
                    line += f"\n[file_path]: {file_path}"
                if line:
                    source_lines.append(f"{line}")
            if source_lines:
                user_message = (
                    f"[참고 소스]\n{chr(10).join(source_lines)}\n\n{user_message}"
                )

        form_id = extras.get("form_id", None)
        form_fields = extras.get("form_fields", {})
        if form_id and form_fields:
            field_schema = json.dumps(form_fields, ensure_ascii=False)
            example_output = json.dumps(
                {form_id: {f["key"]: f"<{f['text']}>" for f in form_fields if "key" in f}},
                ensure_ascii=False,
                indent=2,
            )
            user_message = (
                f"[응답 형식 안내]\n"
                f"아래 양식 필드에 맞춰 반드시 JSON 형태로만 답변하세요. 다른 설명 없이 JSON만 출력하세요.\n"
                f"필드 정의:\n{field_schema}\n"
                f"출력 예시:\n{example_output}\n\n"
                f"{user_message}"
            )

        await event_queue.enqueue_event(
            new_task(
                task_id=task_id,
                context_id=context_id,
                state=TaskState.TASK_STATE_SUBMITTED,
            )
        )

        activity_name = row.get("activity_name", "Unknown")
        job_id = str(uuid.uuid4())
        task_started_evt = new_text_status_update_event(
            task_id=task_id,
            context_id=context_id,
            state=TaskState.TASK_STATE_WORKING,
            text=json.dumps(
                {"goal": f"{activity_name} 작업을 시작합니다."},
                ensure_ascii=False,
            ),
        )
        ParseDict({
            "event_type": "task_started",

            "job_id": job_id
        }, task_started_evt.metadata)
        await event_queue.enqueue_event(task_started_evt)

        inputs = {"messages": [{"role": "user", "content": user_message}]}
        config = {"configurable": {"thread_id": context_id}}
        full_response = ""

        try:
            async for chunk in self._graph.astream(
                inputs, config=config, stream_mode="updates"
            ):
                for node_name, node_output in chunk.items():
                    for msg in node_output.get("messages", []):

                        if getattr(msg, "tool_calls", None):
                            for tc in msg.tool_calls:
                                tool_name = tc["name"]
                                evt = new_text_status_update_event(
                                    task_id=task_id,
                                    context_id=context_id,
                                    state=TaskState.TASK_STATE_WORKING,
                                    text=json.dumps(
                                        {
                                            "tool": tool_name,
                                            "args": tc["args"],
                                            "tool_name": tool_name
                                        },
                                        ensure_ascii=False,
                                    ),
                                )
                                ParseDict({"event_type": "tool_usage_started", "job_id": job_id}, evt.metadata)
                                await event_queue.enqueue_event(evt)
                                if streamer:
                                    await streamer.send_json({"type": "tool_start", "tool": tool_name, "id": tc["id"]})

                        elif getattr(msg, "type", None) == "tool":
                            tool_name = getattr(msg, "name", "")
                            evt = new_text_status_update_event(
                                task_id=task_id,
                                context_id=context_id,
                                state=TaskState.TASK_STATE_WORKING,
                                text=json.dumps(
                                    {
                                        "tool": tool_name,
                                        "tool_name": tool_name,
                                        "result": msg.content,
                                    },
                                    ensure_ascii=False,
                                ),
                            )
                            ParseDict({"event_type": "tool_usage_finished", "job_id": job_id}, evt.metadata)
                            await event_queue.enqueue_event(evt)
                            if streamer:
                                await streamer.send_json({"type": "tool_end", "tool": tool_name, "output": msg.content})

                        elif getattr(msg, "type", None) == "ai":
                            content = msg.content
                            if isinstance(content, list):
                                content = "\n".join(
                                    b["text"]
                                    for b in content
                                    if isinstance(b, dict) and b.get("type") == "text"
                                )
                            if content:
                                full_response = content
                                for token in content.split(" "):
                                    token_text = token + " "
                                    await event_queue.enqueue_event(
                                        new_text_message(
                                            text=token_text,
                                            role=Role.ROLE_AGENT,
                                        )
                                    )
                                    await event_queue.enqueue_event(
                                        new_text_status_update_event(
                                            task_id=task_id,
                                            context_id=context_id,
                                            state=TaskState.TASK_STATE_WORKING,
                                            text=token_text,
                                        )
                                    )
            result_completed_event = new_text_status_update_event(
                task_id=task_id,
                context_id=context_id,
                state=TaskState.TASK_STATE_COMPLETED,
                text=json.dumps({
                    "result": full_response
                }, ensure_ascii=False),
            )
            ParseDict({
                "event_type": "task_completed",
                "job_id": job_id
            }, result_completed_event.metadata)
            await event_queue.enqueue_event(result_completed_event)

            result_job_id = str(uuid.uuid4())
            result_started_event = new_text_status_update_event(
                task_id=task_id,
                context_id=context_id,
                state=TaskState.TASK_STATE_WORKING,
                text=json.dumps({
                    "goal": "최종 결과를 반환합니다.",
                    "name": "최종 결과 반환",
                    "role": "최종 결과 반환",
                    "agent_profile": "/images/chat-icon.png"
                }, ensure_ascii=False)
            )
            ParseDict({
                "event_type": "task_started",
                "job_id": result_job_id
            }, result_started_event.metadata)
            await event_queue.enqueue_event(result_started_event)

            result_completed_event = new_text_status_update_event(
                task_id=task_id,
                context_id=context_id,
                state=TaskState.TASK_STATE_COMPLETED,
                text=_extract_json_text(full_response) if form_id else full_response,
            )
            ParseDict({
                "event_type": "task_completed",
                "job_id": result_job_id
            }, result_completed_event.metadata)
            await event_queue.enqueue_event(result_completed_event)

            artifact_event = new_text_artifact_update_event(
                task_id=task_id,
                context_id=context_id,
                name="assistant_response",
                text=full_response,
                last_chunk=True,
            )
            ParseDict({
                "role": "assistant",
            }, artifact_event.metadata)
            await event_queue.enqueue_event(artifact_event)

        except Exception as e:
            await event_queue.enqueue_event(
                new_text_status_update_event(
                    task_id=task_id,
                    context_id=context_id,
                    state=TaskState.TASK_STATE_FAILED,
                    text=json.dumps({"error": str(e)}, ensure_ascii=False),
                )
            )
