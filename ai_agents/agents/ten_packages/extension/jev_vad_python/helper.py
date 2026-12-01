
import json

from typing import Any

from ten_runtime import AsyncTenEnv, Data, Cmd


async def _send_data(ten_env: AsyncTenEnv, data_name: str, payload: Any | None) -> None:
    ten_env.log_info(f"[Jev] data_send_started name={data_name}")
    data = Data.create(
        name=data_name,
    )

    try:
        if payload is not None:
            data.set_property_from_json(None, json.dumps(payload))
        error = await ten_env.send_data(data)
    except Exception as exc:
        ten_env.log_error(
            f"[Jev] data_send_failed name={data_name} "
            f"error_type={type(exc).__name__}"
        )
        raise
    if error is not None:
        ten_env.log_error(f"[Jev] data_send_failed name={data_name} error_type={type(error).__name__}")
    else:
        ten_env.log_info(f"[Jev] data_send_completed name={data_name}")

async def _send_cmd(ten_env: AsyncTenEnv, cmd_name: str, payload: Any | None) -> None:
    ten_env.log_info(f"[Jev] command_send_started name={cmd_name}")
    cmd = Cmd.create(
        name=cmd_name,
    )

    try:
        if payload is not None:
            cmd.set_property_from_json(None, json.dumps(payload))
        result, error = await ten_env.send_cmd(cmd)
    except Exception as exc:
        ten_env.log_error(
            f"[Jev] command_send_failed name={cmd_name} "
            f"error_type={type(exc).__name__}"
        )
        raise
    if error is not None or result is None:
        ten_env.log_error(
            f"[Jev] command_send_failed name={cmd_name} "
            f"has_result={result is not None} error_type={type(error).__name__}"
        )
    else:
        ten_env.log_info(
            f"[Jev] command_send_completed name={cmd_name} "
            f"status={result.get_status_code()}"
        )