"""实验 04：亲手跑一遍 worker 的 NDJSON 协议。

运行（在仓库根目录）：
    .venv/bin/python learning/labs/04_worker_ping.py

你会看到：
1. worker 启动后先发 ready（类别、方案、字体、ffmpeg 可用性）；
2. ping -> pong，证明常驻进程在听；
3. 请求一个模型文件不存在的方案，worker 回 error，但进程不退出；
4. 再 ping 仍然 pong，这是“任务级错误不杀进程”的直接证据；
5. 关闭 stdin 等价于发 EOF，worker 正常退出。
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONUNBUFFERED"] = "1"

    command = [
        sys.executable, "-m", "shixi2.worker",
        "--config", "config/schemes.yaml",
        "--root", str(ROOT),
    ]
    print("启动:", " ".join(command))
    proc = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin and proc.stdout and proc.stderr

    lines: queue.Queue[str] = queue.Queue()

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip("\n"))

    threading.Thread(target=reader, daemon=True).start()

    def next_event(timeout: float = 10.0) -> dict:
        try:
            line = lines.get(timeout=timeout)
        except queue.Empty as exc:
            raise AssertionError("等 worker 事件超时") from exc
        print("  <-", line[:360])
        return json.loads(line)

    def send(payload: dict) -> None:
        text = json.dumps(payload, ensure_ascii=False)
        print("  ->", text)
        assert proc.stdin is not None
        proc.stdin.write(text + "\n")
        proc.stdin.flush()

    try:
        ready = next_event()
        assert ready["event"] == "ready", "第一条协议必须是 ready"
        assert len(ready["classes"]) == 9, "config/classes.yaml 应映射出 9 类"
        assert len(ready["schemes"]) == 3, "config/schemes.yaml 应有 3 个方案"
        assert all(not scheme["available"] for scheme in ready["schemes"]), \
            "仓库里没有 models/，三个方案都应标记为不可用"
        print(f"  ready: 类别 {len(ready['classes'])} 个，方案 "
              f"{[s['key'] for s in ready['schemes']]}，字体={ready['font']}，"
              f"ffmpeg={ready['ffmpeg']}")

        send({"id": 1, "op": "ping"})
        pong = next_event()
        assert pong == {"event": "pong", "id": 1}

        send({"id": 2, "op": "predict_images", "scheme": "s1_640",
              "files": [str(ROOT / "不存在.jpg")]})
        error = next_event()
        assert error["event"] == "error" and error["id"] == 2
        assert "模型文件不存在" in error["message"], error
        print("  error 符合预期：模型缺失时回任务级错误，而不是崩溃")

        send({"id": 3, "op": "ping"})
        assert next_event() == {"event": "pong", "id": 3}

        proc.stdin.close()
        code = proc.wait(timeout=10)
        print(f"\n关闭 stdin 后 worker 退出码：{code}")
        assert code == 0, "EOF 应让 worker 正常退出"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        stderr = proc.stderr.read() if proc.stderr else ""
        tail = [line for line in stderr.strip().splitlines() if line][-6:]
        if tail:
            print("worker stderr（最后几行）：")
            for line in tail:
                print("  " + line)

    print("\nPASS 04：ready / ping / 任务级 error / 进程存活 / EOF 退出全部符合预期")


if __name__ == "__main__":
    main()
