"""Execute a small notebook without nbformat/nbclient dependencies."""

from __future__ import annotations

import json
from pathlib import Path

from jupyter_client import KernelManager


NOTEBOOK = Path(__file__).resolve().parent / "complexity_analysis.ipynb"


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    manager = KernelManager(kernel_name="python3")
    manager.start_kernel(cwd=str(Path(__file__).resolve().parents[2]))
    client = manager.client()
    client.start_channels()
    client.wait_for_ready(timeout=60)
    execution_count = 0
    try:
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            execution_count += 1
            message_id = client.execute("".join(cell["source"]), stop_on_error=True)
            outputs = []
            while True:
                message = client.get_iopub_msg(timeout=120)
                if message["parent_header"].get("msg_id") != message_id:
                    continue
                message_type = message["msg_type"]
                content = message["content"]
                if message_type == "status" and content["execution_state"] == "idle":
                    break
                if message_type == "execute_result":
                    outputs.append(
                        {
                            "output_type": "execute_result",
                            "execution_count": execution_count,
                            "metadata": content.get("metadata", {}),
                            "data": content["data"],
                        }
                    )
                elif message_type == "display_data":
                    outputs.append(
                        {
                            "output_type": "display_data",
                            "metadata": content.get("metadata", {}),
                            "data": content["data"],
                        }
                    )
                elif message_type == "stream":
                    outputs.append(
                        {
                            "output_type": "stream",
                            "name": content["name"],
                            "text": content["text"],
                        }
                    )
                elif message_type == "error":
                    raise RuntimeError("\n".join(content["traceback"]))
            cell["execution_count"] = execution_count
            cell["outputs"] = outputs
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)

    NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(f"Executed {execution_count} code cells in {NOTEBOOK}")


if __name__ == "__main__":
    main()
