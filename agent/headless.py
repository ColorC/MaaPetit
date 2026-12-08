"""Headless, zero-focus-steal CLI runner for MaaPetit (gamedex integration).

Runs MaaPetit background UI inspection and claim tasks directly via MaaFramework's
Win32Controller using FramePool/PrintWindow + PostMessage without launching the
Tauri GUI window, triggering UAC, moving the OS cursor, or stealing foreground focus.

Exit codes (aligned with gamedex hosting conventions):
  0  - Command / task completed successfully.
  75 - Safe yield (game window missing/minimized, UIPI elevation mismatch for input,
       or foreground-only task refused under strict no-steal policy).
  1  - Execution error / task failed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import datetime as dt
import gc
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any

AGENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AGENT_DIR.parent
for _candidate in (str(PROJECT_ROOT), str(AGENT_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from no_steal import is_strict_no_steal  # noqa: E402
from start_game import game_window  # noqa: E402

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_YIELD = 75

# Task name -> (pipeline entry node, supports strict zero-focus background mode, description)
TASKS: dict[str, tuple[str, bool, str]] = {
    "inspect_daily_ui": ("MaaPetit_InspectUI", True, "只读采图与全屏 OCR 自检（不发送任何键鼠输入）"),
    "claim_mail": ("MaaPetit_ClaimMail", True, "飞件箱一键领取（后台纯窗口消息）"),
    "claim_events": ("MaaPetit_ClaimEvents", True, "活动中心签到与安全领奖（后台纯窗口消息）"),
    "claim_footprints": ("MaaPetit_ClaimFootprints", True, "络米足迹手册领取（后台纯窗口消息）"),
    "claim_encyclopedia": ("MaaPetit_ClaimEncyclopedia", True, "万象收藏领取（后台纯窗口消息）"),
    "redeem_codes": ("MaaPetit_RedeemCodes", True, "兑换码兑换（后台纯窗口消息）"),
    "close_game": ("MaaPetit_CloseGame", True, "向游戏窗口发送 WM_CLOSE 正常关闭"),
    "claim_bazaar_daily": ("MaaPetit_ClaimBazaarDaily", False, "星空街市每日交游（含 3D 寻路，前台任务）"),
    "auto_navigate": ("MaaPetit_AutoNavigate", False, "3D 自动寻路（前台任务）"),
    "fishing_spot": ("MaaPetit_Fishing", False, "定点自动钓鱼（前台任务）"),
    "fishing_coastal": ("MaaPetit_CoastalFishing", False, "海岸巡逻自动钓鱼（前台任务）"),
    "fishing_bazaar_bridge": ("MaaPetit_BazaarBridgeFishing", False, "星空街市绕桥自动钓鱼（前台任务）"),
}


def _configure_stdio() -> None:
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _is_process_elevated() -> bool:
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _query_target_elevation(pid: int) -> bool | None:
    if os.name != "nt" or pid <= 0:
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    adv.OpenProcessToken.restype = wintypes.BOOL
    adv.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    adv.GetTokenInformation.restype = wintypes.BOOL

    h_proc = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h_proc:
        return None
    tok = wintypes.HANDLE()
    try:
        if not adv.OpenProcessToken(h_proc, 0x0008, ctypes.byref(tok)):  # TOKEN_QUERY
            return None
        try:
            elevated = wintypes.DWORD(0)
            ret = wintypes.DWORD(0)
            if adv.GetTokenInformation(tok, 20, ctypes.byref(elevated), ctypes.sizeof(elevated), ctypes.byref(ret)):
                return bool(elevated.value)
            return None
        finally:
            k32.CloseHandle(tok)
    finally:
        k32.CloseHandle(h_proc)


def inspect_window_status() -> dict[str, Any]:
    """Read-only status check of the running PetitPlanet window and UIPI boundary."""
    proc_elevated = _is_process_elevated()
    info: dict[str, Any] = {
        "checked_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "strict_no_steal": is_strict_no_steal(),
        "process_elevated": proc_elevated,
        "found": False,
        "hwnd": None,
        "class_name": None,
        "pid": None,
        "title": None,
        "client_size": None,
        "minimized": None,
        "foreground": None,
        "target_elevated": None,
        "uipi_input_blocked": False,
    }
    if os.name != "nt":
        info["reason"] = "Windows only"
        return info

    found = game_window()
    if not found:
        info["reason"] = "PetitPlanet window not found"
        return info

    hwnd, class_name = found
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    u32.GetForegroundWindow.restype = wintypes.HWND
    u32.IsIconic.argtypes = [wintypes.HWND]
    u32.IsIconic.restype = wintypes.BOOL
    u32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    u32.GetClientRect.restype = wintypes.BOOL
    u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u32.GetWindowTextW.restype = ctypes.c_int
    u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u32.GetWindowThreadProcessId.restype = wintypes.DWORD

    pid = wintypes.DWORD(0)
    u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    rect = wintypes.RECT()
    u32.GetClientRect(hwnd, ctypes.byref(rect))
    title_buf = ctypes.create_unicode_buffer(257)
    u32.GetWindowTextW(hwnd, title_buf, len(title_buf))

    target_elevated = _query_target_elevation(int(pid.value))
    uipi_blocked = bool(target_elevated and not proc_elevated)

    info.update(
        found=True,
        hwnd=int(hwnd),
        class_name=class_name,
        pid=int(pid.value),
        title=title_buf.value,
        client_size=[int(rect.right - rect.left), int(rect.bottom - rect.top)],
        minimized=bool(u32.IsIconic(hwnd)),
        foreground=int(u32.GetForegroundWindow() or 0) == int(hwnd),
        target_elevated=target_elevated,
        uipi_input_blocked=uipi_blocked,
    )
    if uipi_blocked:
        info["uipi_note"] = (
            "PetitPlanet.exe runs elevated (requireAdministrator); medium-IL processes cannot "
            "deliver Win32 messages across UIPI. Run from an elevated session/task to send input."
        )
    return info


_MAAFW_OPENED = False


def _load_maafw():
    global _MAAFW_OPENED
    maafw_dir = PROJECT_ROOT / "maafw"
    if maafw_dir.is_dir():
        os.environ["MAAFW_BINARY_PATH"] = str(maafw_dir)
    # Import AgentServer (via registration) BEFORE Library.open so it never
    # resets Library.framework() ctypes argtypes after handles are allocated.
    from registration import local_registration  # noqa: F401
    from maa.controller import Win32Controller
    from maa.define import MaaWin32InputMethodEnum, MaaWin32ScreencapMethodEnum
    from maa.library import Library
    from maa.resource import Resource
    from maa.tasker import Tasker

    if maafw_dir.is_dir() and not _MAAFW_OPENED:
        Library.open(maafw_dir)
        _MAAFW_OPENED = True
    return Win32Controller, MaaWin32InputMethodEnum, MaaWin32ScreencapMethodEnum, Resource, Tasker


def resolve_mumu_adb_serial(mumu_path: str, mumu_index: int) -> tuple[str | None, str]:
    """Query MuMuManager.exe for the live loopback ADB host:port of a MuMu 12 instance."""
    root = Path(mumu_path)
    candidates = [
        root / "nx_main" / "MuMuManager.exe",
        root / "shell" / "MuMuManager.exe",
    ]
    mgr = next((p for p in candidates if p.is_file()), None)
    if mgr is None:
        return None, f"MuMuManager.exe not found under {mumu_path}"
    try:
        proc = subprocess.run(
            [str(mgr), "info", "-v", str(int(mumu_index))],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
    except Exception as exc:
        return None, f"MuMuManager info failed: {exc}"
    raw = (proc.stdout or "").strip()
    start = raw.find("{")
    if start < 0:
        return None, f"MuMuManager returned non-JSON output: {raw[:200]}"
    try:
        data = json.loads(raw[start:])
    except Exception as exc:
        return None, f"MuMuManager JSON parse error: {exc}"
    if "index" not in data and isinstance(data, dict):
        data = next(
            (v for v in data.values() if isinstance(v, dict) and str(v.get("index")) == str(int(mumu_index))),
            data,
        )
    if not data.get("is_android_started"):
        return None, f"MuMu#{mumu_index} Android is not started"
    host = str(data.get("adb_host_ip") or "127.0.0.1")
    port = int(data.get("adb_port") or 0)
    if port < 1024:
        return None, f"MuMu#{mumu_index} returned invalid adb_port={port}"
    return f"{host}:{port}", ""


@contextmanager
def _private_adb_server(adb_path: str, port: int | None):
    """Ensure a private ADB daemon on `port` is listening without leaking stdio handles.

    If `port` is None or 5037 (shared server), does nothing. If `port` is already
    listening, reuses it without stopping it on exit. Otherwise spawns
    `adb -L tcp:<port> server nodaemon` with DEVNULL stdio and stops only the
    process we spawned upon exit, preventing background-handle hangs in remote runners.
    """
    if port is None or int(port) < 1024 or int(port) == 5037:
        yield
        return
    port_i = int(port)
    prev_env = os.environ.get("ANDROID_ADB_SERVER_PORT")
    os.environ["ANDROID_ADB_SERVER_PORT"] = str(port_i)

    def _is_listening() -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port_i), timeout=0.2):
                return True
        except OSError:
            return False

    proc: subprocess.Popen | None = None
    try:
        if not _is_listening() and adb_path and Path(adb_path).is_file():
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                [adb_path, "-L", f"tcp:{port_i}", "server", "nodaemon"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline and proc.poll() is None:
                if _is_listening():
                    break
                time.sleep(0.1)
        yield
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if prev_env is None:
            os.environ.pop("ANDROID_ADB_SERVER_PORT", None)
        else:
            os.environ["ANDROID_ADB_SERVER_PORT"] = prev_env


def _connect_adb_controller(
    adb_path: str,
    address: str,
    *,
    mumu_path: str = "",
    mumu_index: int | None = None,
    adb_server_port: int | None = None,
):
    errors: list[str] = []
    resolved = (address or "").strip()
    if adb_server_port is not None and int(adb_server_port) >= 1024:
        os.environ["ANDROID_ADB_SERVER_PORT"] = str(int(adb_server_port))

    if (not resolved or resolved.lower() == "auto") and mumu_path and mumu_index is not None:
        resolved_mumu, err = resolve_mumu_adb_serial(mumu_path, mumu_index)
        if not resolved_mumu:
            errors.append(err)
            return None, None, "", errors
        resolved = resolved_mumu

    if not resolved:
        errors.append("adb_serial is empty and no MuMu instance specified")
        return None, None, "", errors

    if adb_path and Path(adb_path).is_file() and ":" in resolved:
        try:
            cmd = [adb_path]
            if adb_server_port is not None and int(adb_server_port) >= 1024:
                cmd += ["-H", "127.0.0.1", "-P", str(int(adb_server_port))]
            cmd += ["connect", resolved]
            subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                check=False,
            )
        except Exception as exc:
            errors.append(f"adb pre-connect warning ({resolved}): {exc}")

    _load_maafw()
    from maa.controller import AdbController
    from maa.define import MaaAdbInputMethodEnum, MaaAdbScreencapMethodEnum

    maafw_dir = Path(os.environ.get("MAAFW_BINARY_PATH") or (PROJECT_ROOT / "maafw"))
    agent_bin = maafw_dir / "MaaAgentBinary"
    cfg: dict[str, Any] = {}
    if mumu_path and mumu_index is not None:
        cfg = {
            "extras": {
                "mumu": {
                    "enable": True,
                    "path": mumu_path,
                    "index": int(mumu_index),
                }
            }
        }
    sc_method = (
        getattr(MaaAdbScreencapMethodEnum, "EmulatorExtras", MaaAdbScreencapMethodEnum.Default)
        if cfg
        else MaaAdbScreencapMethodEnum.Default
    )
    in_method = (
        getattr(MaaAdbInputMethodEnum, "EmulatorExtras", MaaAdbInputMethodEnum.Default)
        if cfg
        else MaaAdbInputMethodEnum.Default
    )
    try:
        ctrl = AdbController(
            adb_path=adb_path,
            address=resolved,
            screencap_methods=sc_method,
            input_methods=in_method,
            config=cfg,
            agent_path=str(agent_bin) if agent_bin.is_dir() else AdbController.AGENT_BINARY_PATH,
        )
        ctrl.set_screenshot_target_short_side(720)
        if ctrl.post_connection().wait().succeeded:
            method_label = f"Adb(MuMu#{mumu_index})" if cfg else "Adb"
            return ctrl, method_label, resolved, errors
        errors.append(f"adb connect failed ({resolved})")
    except Exception as exc:
        errors.append(f"adb exception ({resolved}): {exc}")
    return None, None, resolved, errors


def _connect_background_controller(hwnd: int, *, read_only: bool = False):
    Win32Controller, InputEnum, CapEnum, _, _ = _load_maafw()
    # Use PostMessage (never Seize / WithCursorPos); read-only probes never post any input.
    _ = read_only
    input_method = InputEnum.PostMessage
    candidates = (
        ("FramePool", CapEnum.FramePool),
        ("PrintWindow", CapEnum.PrintWindow),
        ("DXGI_DesktopDup_Window", CapEnum.DXGI_DesktopDup_Window),
    )
    errors: list[str] = []
    for name, cap_method in candidates:
        try:
            ctrl = Win32Controller(hwnd, cap_method, input_method, input_method)
            ctrl.set_screenshot_target_short_side(720)
            if ctrl.post_connection().wait().succeeded:
                return ctrl, name, errors
            errors.append(f"{name}: connect failed")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return None, None, errors


def _emit_result(payload: dict[str, Any], out_dir: Path | None) -> None:
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def cmd_list_tasks(_args) -> int:
    rows = [
        {"name": name, "entry": entry, "background_safe": bg, "description": desc}
        for name, (entry, bg, desc) in TASKS.items()
    ]
    print(json.dumps({"strict_no_steal": is_strict_no_steal(), "tasks": rows}, ensure_ascii=False, indent=2))
    return EXIT_OK


def cmd_status(args) -> int:
    status = inspect_window_status()
    _emit_result(status, args.out)
    return EXIT_OK if status["found"] else EXIT_YIELD


def cmd_probe(args) -> int:
    status = inspect_window_status()
    result: dict[str, Any] = {"action": "probe", "window": status, "ok": False}
    if not status["found"]:
        result["state"] = "game_not_running"
        _emit_result(result, args.out)
        return EXIT_YIELD
    if status["minimized"]:
        result["state"] = "game_minimized"
        _emit_result(result, args.out)
        return EXIT_YIELD

    fg_before = status["foreground"]
    ctrl, cap_name, errors = _connect_background_controller(status["hwnd"], read_only=True)
    result["screencap_method"] = cap_name
    result["screencap_errors"] = errors
    if ctrl is None:
        result["state"] = "screencap_unavailable"
        _emit_result(result, args.out)
        return EXIT_YIELD

    cap = ctrl.post_screencap().wait()
    frame = ctrl.cached_image if cap.succeeded else None
    if frame is None:
        result["state"] = "screencap_empty"
        _emit_result(result, args.out)
        return EXIT_FAIL

    h, w = frame.shape[:2]
    non_black_ratio = float((frame > 8).any(axis=2).mean())
    result["frame_size"] = [int(w), int(h)]
    result["non_black_ratio"] = round(non_black_ratio, 4)

    if args.out is not None:
        import cv2

        args.out.mkdir(parents=True, exist_ok=True)
        shot_path = args.out / "probe.png"
        ok, buf = cv2.imencode(".png", frame)
        if ok:
            shot_path.write_bytes(buf.tobytes())
            result["screenshot"] = str(shot_path)

    if args.ocr:
        _, _, _, Resource, Tasker = _load_maafw()
        res = Resource()
        res.use_cpu()
        if res.post_bundle(PROJECT_ROOT / "resource").wait().succeeded:
            tasker = Tasker()
            if tasker.bind(res, ctrl):
                from maa.pipeline import JOCR

                detail = tasker.post_recognition("OCR", JOCR(roi=(0, 0, w, h), expected=[".*"]), frame).wait().get()
                texts: list[str] = []
                if detail and detail.nodes:
                    rec = detail.nodes[-1].recognition
                    for item in (getattr(rec, "filtered_results", None) or getattr(rec, "all_results", None) or []):
                        t = getattr(item, "text", None)
                        if t:
                            texts.append(str(t).strip())
                result["ocr_count"] = len(texts)
                result["ocr_sample"] = texts[:25]

    after = inspect_window_status()
    result["foreground_unchanged"] = after["foreground"] == fg_before
    result["ok"] = non_black_ratio > 0.01
    result["state"] = "ok" if result["ok"] else "blank_frame"
    _emit_result(result, args.out)
    return EXIT_OK if result["ok"] else EXIT_FAIL


def cmd_run(args) -> int:
    if args.task not in TASKS:
        _emit_result({"ok": False, "state": "unknown_task", "task": args.task}, args.out)
        return EXIT_FAIL

    entry, bg_safe, _ = TASKS[args.task]
    os.environ.setdefault("MAAPETIT_FAIL_ON_FOREGROUND_REQUIRED", "1")
    read_only_task = args.task == "inspect_daily_ui"

    status = inspect_window_status()
    result: dict[str, Any] = {
        "action": "run",
        "task": args.task,
        "entry": entry,
        "background_safe": bg_safe,
        "strict_no_steal": is_strict_no_steal(),
        "window": status,
        "ok": False,
    }
    if not status["found"]:
        result["state"] = "game_not_running"
        _emit_result(result, args.out)
        return EXIT_YIELD
    if status["minimized"]:
        result["state"] = "game_minimized"
        _emit_result(result, args.out)
        return EXIT_YIELD
    if is_strict_no_steal() and not bg_safe and not status["foreground"]:
        result["state"] = "foreground_required_refused"
        result["reason"] = f"任务 {args.task} 依赖前台控制，严格不抢鼠标和前台模式下已安全让路。"
        _emit_result(result, args.out)
        return EXIT_YIELD
    if not read_only_task and status["uipi_input_blocked"]:
        result["state"] = "uipi_elevation_required"
        result["reason"] = status.get("uipi_note")
        _emit_result(result, args.out)
        return EXIT_YIELD

    _, _, _, Resource, Tasker = _load_maafw()
    log_dir = (args.out / "maafw") if args.out else (PROJECT_ROOT / "logs" / "headless")
    log_dir.mkdir(parents=True, exist_ok=True)
    Tasker.set_log_dir(str(log_dir))
    Tasker.set_save_on_error(True)

    ctrl, cap_name, errors = _connect_background_controller(status["hwnd"], read_only=read_only_task)
    result["screencap_method"] = cap_name
    result["screencap_errors"] = errors
    if ctrl is None:
        result["state"] = "screencap_unavailable"
        _emit_result(result, args.out)
        return EXIT_YIELD

    res = Resource()
    res.use_cpu()
    if not res.post_bundle(PROJECT_ROOT / "resource").wait().succeeded:
        result["state"] = "resource_load_failed"
        _emit_result(result, args.out)
        return EXIT_FAIL

    from registration import local_registration

    extra_param: dict[str, Any] = {}
    if getattr(args, "param_file", None):
        extra_param = json.loads(Path(args.param_file).read_text(encoding="utf-8-sig"))
    elif args.param:
        extra_param = json.loads(args.param)
    override: dict[str, Any] = {
        "MaaPetit_FocusLost": {"custom_action_param": {"mode": "background"}},
        "MaaPetit_DisplayProfile": {"custom_action_param": {"profile": args.display}},
    }
    if extra_param:
        override[entry] = {"custom_action_param": extra_param}

    t0 = time.monotonic()
    with local_registration(res) as handlers:
        from action import bazaar_bridge_fishing as _bazaar_bridge_fishing  # noqa: F401
        from action import claim_tasks as _claim_tasks  # noqa: F401
        from action import close_game as _close_game  # noqa: F401
        from action import coastal_fishing as _coastal_fishing  # noqa: F401
        from action import daily_config as _daily_config  # noqa: F401
        from action import daily_tasks as _daily_tasks  # noqa: F401
        from action import exploration as _exploration  # noqa: F401
        from action import fishing as _fishing  # noqa: F401
        from action import game_key as _game_key  # noqa: F401
        from action import start_game as _start_game  # noqa: F401
        from recognition import ui_template as _ui_template  # noqa: F401

    tasker = Tasker()
    if not tasker.bind(res, ctrl):
        result["state"] = "tasker_bind_failed"
        _emit_result(result, args.out)
        return EXIT_FAIL

    timed_out = False

    def _on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        try:
            tasker.post_stop()
        except Exception:
            pass

    timer = threading.Timer(max(10, int(args.timeout)), _on_timeout)
    timer.daemon = True
    timer.start()
    try:
        detail = tasker.post_task(entry, override).wait().get()
    finally:
        timer.cancel()
        for handler in handlers.values():
            cb = getattr(handler, "callback_finished", None)
            if cb is not None:
                cb.wait(timeout=5.0)
        try:
            tasker.post_stop().wait()
        except Exception:
            pass

    elapsed_s = round(time.monotonic() - t0, 2)
    succeeded = bool(detail and detail.status.succeeded) and not timed_out
    result.update(
        ok=succeeded,
        state="timeout" if timed_out else ("ok" if succeeded else "failed"),
        elapsed_seconds=elapsed_s,
    )
    _emit_result(result, args.out)
    return EXIT_OK if succeeded else EXIT_FAIL


def _extract_ocr_boxes(detail) -> list[Any]:
    from automator.states import OCRBox

    boxes: list[OCRBox] = []
    if detail is None or not getattr(detail, "nodes", None):
        return boxes
    rec = detail.nodes[-1].recognition
    items = getattr(rec, "filtered_results", None) or getattr(rec, "all_results", None) or []
    for item in items:
        text = getattr(item, "text", None)
        raw_box = getattr(item, "box", None)
        score = float(getattr(item, "score", 1.0) or 1.0)
        if isinstance(item, dict):
            text = item.get("text", text)
            raw_box = item.get("box", raw_box)
            score = float(item.get("score", score) or 1.0)
        if not text:
            continue
        norm = (0, 0, 0, 0)
        if hasattr(raw_box, "x") and hasattr(raw_box, "y") and hasattr(raw_box, "w") and hasattr(raw_box, "h"):
            norm = (int(raw_box.x), int(raw_box.y), int(raw_box.w), int(raw_box.h))
        elif isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            norm = (int(raw_box[0]), int(raw_box[1]), int(raw_box[2]), int(raw_box[3]))
        boxes.append(OCRBox(text=str(text).strip(), box=norm, score=score))
    return boxes


def _capture_and_observe_win32(out_dir: Path | None = None) -> tuple[int, dict[str, Any], Any, list[Any]]:
    from automator.states import ScreenClassifier

    status = inspect_window_status()
    payload: dict[str, Any] = {"window": status, "ok": False}
    if not status["found"]:
        payload["state"] = "game_not_running"
        return EXIT_YIELD, payload, None, []
    if status["minimized"]:
        payload["state"] = "game_minimized"
        return EXIT_YIELD, payload, None, []

    fg_before = status["foreground"]
    ctrl, cap_name, errors = _connect_background_controller(status["hwnd"], read_only=True)
    payload["screencap_method"] = cap_name
    payload["screencap_errors"] = errors
    if ctrl is None:
        payload["state"] = "screencap_unavailable"
        return EXIT_YIELD, payload, None, []

    cap = ctrl.post_screencap().wait()
    frame = ctrl.cached_image if cap.succeeded else None
    if frame is None:
        payload["state"] = "screencap_empty"
        return EXIT_FAIL, payload, None, []

    h, w = frame.shape[:2]
    payload["frame_size"] = [int(w), int(h)]
    if out_dir is not None:
        import cv2

        out_dir.mkdir(parents=True, exist_ok=True)
        shot_path = out_dir / "observe.png"
        ok_enc, buf = cv2.imencode(".png", frame)
        if ok_enc:
            shot_path.write_bytes(buf.tobytes())
            payload["screenshot"] = str(shot_path)

    _, _, _, Resource, Tasker = _load_maafw()
    res = Resource()
    res.use_cpu()
    ocr_boxes: list[Any] = []
    if res.post_bundle(PROJECT_ROOT / "resource").wait().succeeded:
        tasker = Tasker()
        if tasker.bind(res, ctrl):
            from maa.pipeline import JOCR

            detail = tasker.post_recognition("OCR", JOCR(roi=(0, 0, w, h), expected=[".*"]), frame).wait().get()
            ocr_boxes = _extract_ocr_boxes(detail)

    obs = ScreenClassifier().classify(frame, ocr_boxes)
    after = inspect_window_status()
    payload["foreground_unchanged"] = after["foreground"] == fg_before
    payload["observation"] = obs.to_dict()
    payload["ocr_boxes"] = [{"text": b.text, "box": list(b.box), "score": round(b.score, 3)} for b in ocr_boxes[:40]]
    payload["ok"] = True
    payload["state"] = "ok"
    return EXIT_OK, payload, obs, ocr_boxes


def cmd_capabilities(args) -> int:
    from automator.capabilities import describe_transport

    status = inspect_window_status() if args.transport in ("win32", "win32_bg", "win32_strict_bg", "pc_bg") else None
    elevated = bool(status and status.get("process_elevated"))
    caps = describe_transport(args.transport, elevated=elevated)
    payload: dict[str, Any] = {
        "action": "capabilities",
        "ok": True,
        "capabilities": caps.to_dict(),
    }
    if status is not None:
        payload["window"] = status
    _emit_result(payload, args.out)
    return EXIT_OK


def _capture_and_observe_adb(
    adb_path: str,
    adb_serial: str,
    *,
    mumu_path: str = "",
    mumu_index: int | None = None,
    adb_server_port: int | None = None,
    out_dir: Path | None = None,
) -> tuple[int, dict[str, Any], Any, list[Any]]:
    from automator.states import ScreenClassifier

    payload: dict[str, Any] = {
        "transport": "adb_touch",
        "adb_serial": adb_serial,
        "adb_server_port": adb_server_port,
        "mumu_index": mumu_index,
        "ok": False,
    }
    with _private_adb_server(adb_path, adb_server_port):
        ctrl, cap_name, resolved_serial, errors = _connect_adb_controller(
            adb_path,
            adb_serial,
            mumu_path=mumu_path,
            mumu_index=mumu_index,
            adb_server_port=adb_server_port,
        )
        if resolved_serial:
            payload["adb_serial"] = resolved_serial
        payload["screencap_method"] = cap_name
        payload["screencap_errors"] = errors
        if ctrl is None:
            payload["state"] = "adb_connect_failed"
            return EXIT_YIELD, payload, None, []

        cap = ctrl.post_screencap().wait()
        frame = ctrl.cached_image if cap.succeeded else None
        if frame is None:
            payload["state"] = "screencap_empty"
            return EXIT_FAIL, payload, None, []

        h, w = frame.shape[:2]
        payload["frame_size"] = [int(w), int(h)]
        if out_dir is not None:
            import cv2

            out_dir.mkdir(parents=True, exist_ok=True)
            shot_path = out_dir / "observe.png"
            ok_enc, buf = cv2.imencode(".png", frame)
            if ok_enc:
                shot_path.write_bytes(buf.tobytes())
                payload["screenshot"] = str(shot_path)

        _, _, _, Resource, Tasker = _load_maafw()
        res = Resource()
        res.use_cpu()
        ocr_boxes: list[Any] = []
        if res.post_bundle(PROJECT_ROOT / "resource").wait().succeeded:
            tasker = Tasker()
            if tasker.bind(res, ctrl):
                from maa.pipeline import JOCR

                detail = tasker.post_recognition("OCR", JOCR(roi=(0, 0, w, h), expected=[".*"]), frame).wait().get()
                ocr_boxes = _extract_ocr_boxes(detail)

        obs = ScreenClassifier().classify(frame, ocr_boxes)
        payload["foreground_unchanged"] = True
        payload["observation"] = obs.to_dict()
        payload["ocr_boxes"] = [{"text": b.text, "box": list(b.box), "score": round(b.score, 3)} for b in ocr_boxes[:40]]
        payload["ok"] = True
        payload["state"] = "ok"
        # Destroy MaaFramework C++ handles while private ADB server & env are still active
        tasker = None
        res = None
        ctrl = None
        gc.collect()
        return EXIT_OK, payload, obs, ocr_boxes


def cmd_observe(args) -> int:
    from automator.story_facility import QuestParser

    if getattr(args, "transport", "win32_strict_bg") == "adb_touch":
        rc, payload, obs, _ = _capture_and_observe_adb(
            args.adb_path,
            args.adb_serial,
            mumu_path=args.mumu_path,
            mumu_index=args.mumu_index,
            adb_server_port=getattr(args, "adb_server_port", None),
            out_dir=args.out,
        )
    else:
        rc, payload, obs, _ = _capture_and_observe_win32(args.out)
    payload["action"] = "observe"
    if obs is not None:
        nearby = obs.interact_prompt.target if obs.interact_prompt else ""
        parsed = QuestParser().parse(obs.active_quest, nearby_interact=nearby)
        payload["parsed_quest"] = parsed.to_dict() if parsed else None
    _emit_result(payload, args.out)
    return rc


def cmd_plan_daily(args) -> int:
    from automator.capabilities import describe_transport
    from automator.daily_facility import DailyLedger, DailyOrchestrator

    elevated = _is_process_elevated()
    caps = describe_transport(args.transport, elevated=elevated)
    ledger = DailyLedger(args.ledger) if args.ledger else None
    plan = DailyOrchestrator(ledger=ledger).build_plan(caps)
    payload = {"action": "plan-daily", "ok": True, "plan": plan}
    _emit_result(payload, args.out)
    return EXIT_OK


def cmd_plan_story(args) -> int:
    from automator.capabilities import describe_transport
    from automator.story_facility import StoryQuestFacility

    elevated = _is_process_elevated()
    caps = describe_transport(args.transport, elevated=elevated)
    if args.transport == "adb_touch" and (getattr(args, "adb_serial", "") or getattr(args, "mumu_index", None) is not None):
        rc, payload, obs, _ = _capture_and_observe_adb(
            args.adb_path,
            args.adb_serial,
            mumu_path=args.mumu_path,
            mumu_index=args.mumu_index,
            adb_server_port=getattr(args, "adb_server_port", None),
            out_dir=args.out,
        )
    else:
        rc, payload, obs, _ = _capture_and_observe_win32(args.out)
    payload["action"] = "plan-story"
    if obs is not None:
        payload["story_plan"] = StoryQuestFacility().plan_from_observation(obs, caps)
    _emit_result(payload, args.out)
    return rc


def cmd_plan_homestead(args) -> int:
    from automator.capabilities import describe_transport
    from automator.homestead import HomesteadBlueprint, HomesteadPlanner, starter_island_blueprint

    bp = HomesteadBlueprint.load(args.blueprint) if args.blueprint else starter_island_blueprint()
    inv = json.loads(args.inventory.read_text(encoding="utf-8-sig")) if args.inventory else {}
    completed: set[str] = set()
    if args.checkpoint and args.checkpoint.is_file():
        completed = set(json.loads(args.checkpoint.read_text(encoding="utf-8-sig")).get("completed_ids", []))
    caps = describe_transport(args.transport, elevated=_is_process_elevated())
    plan = HomesteadPlanner().plan(bp, caps, owned_inventory=inv, completed_ids=completed)
    payload = {"action": "plan-homestead", "ok": plan.valid, "plan": plan.to_dict()}
    _emit_result(payload, args.out)
    return EXIT_OK if plan.valid else EXIT_FAIL


def cmd_export_starter_blueprint(args) -> int:
    from automator.homestead import starter_island_blueprint

    bp = starter_island_blueprint()
    bp.save(args.out_file)
    payload = {
        "action": "export-starter-blueprint",
        "ok": True,
        "path": str(args.out_file),
        "name": bp.name,
        "zones": len(bp.zones),
        "terrain_ops": len(bp.terrain_ops),
        "placements": len(bp.placements),
        "validation_errors": bp.validate(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return EXIT_OK


def cmd_run_facility(args) -> int:
    from automator.capabilities import AdbTouchBackend, Win32StrictBackgroundBackend
    from automator.daily_facility import DailyLedger, DailyOrchestrator
    from automator.event_facility import EventAutomationFacility
    from automator.farming_facility import FarmingFacility
    from automator.homestead import HomesteadBlueprint, HomesteadBuilderFacility, starter_island_blueprint
    from automator.merchant_facility import MerchantAndShopFacility
    from automator.navigator import MapBeaconNavigator
    from automator.player_loop import AutonomousPlayerAgent
    from automator.state_machine import StateMachineEngine
    from automator.story_facility import StoryQuestFacility

    adb_ctx = (
        _private_adb_server(args.adb_path, getattr(args, "adb_server_port", None))
        if args.transport == "adb_touch"
        else _private_adb_server("", None)
    )
    with adb_ctx:
        status: dict[str, Any] | None = None
        if args.transport == "adb_touch":
            if not getattr(args, "adb_path", "") or (
                not getattr(args, "adb_serial", "") and getattr(args, "mumu_index", None) is None
            ):
                _emit_result(
                    {
                        "action": "run-facility",
                        "ok": False,
                        "state": "adb_args_required",
                        "reason": "使用 adb_touch 需要提供 --adb-path 与 --adb-serial（或 --mumu-path + --mumu-index 自动解析）。",
                    },
                    args.out,
                )
                return EXIT_YIELD
            ctrl, cap_name, resolved_serial, errors = _connect_adb_controller(
                args.adb_path,
                args.adb_serial,
                mumu_path=args.mumu_path,
                mumu_index=args.mumu_index,
                adb_server_port=getattr(args, "adb_server_port", None),
            )
            if ctrl is None:
                _emit_result({"action": "run-facility", "ok": False, "state": "adb_connect_failed", "errors": errors}, args.out)
                return EXIT_YIELD
            backend: Any = AdbTouchBackend(controller=ctrl, serial=resolved_serial)
        else:
            status = inspect_window_status()
            if not status["found"] or status["minimized"]:
                _emit_result({"action": "run-facility", "ok": False, "state": "game_unavailable", "window": status}, args.out)
                return EXIT_YIELD
            ctrl, cap_name, errors = _connect_background_controller(status["hwnd"], read_only=True)
            if ctrl is None:
                _emit_result({"action": "run-facility", "ok": False, "state": "screencap_unavailable", "errors": errors}, args.out)
                return EXIT_YIELD

            def _cap_win32():
                job = ctrl.post_screencap().wait()
                if not job.succeeded or ctrl.cached_image is None:
                    raise RuntimeError("FramePool 截图失败")
                return ctrl.cached_image

            backend = Win32StrictBackgroundBackend(
                capture_fn=_cap_win32,
                elevated=bool(status.get("process_elevated")),
                ui_cursor_unlocked=False,
            )

        _, _, _, Resource, Tasker = _load_maafw()
        res = Resource()
        res.use_cpu()
        res.post_bundle(PROJECT_ROOT / "resource").wait()
        tasker = Tasker()
        tasker.bind(res, ctrl)
        from maa.pipeline import JOCR

        def _ocr(frame):
            fh, fw = frame.shape[:2]
            detail = tasker.post_recognition("OCR", JOCR(roi=(0, 0, fw, fh), expected=[".*"]), frame).wait().get()
            return _extract_ocr_boxes(detail)

        engine = StateMachineEngine(backend, _ocr)

        if args.facility == "daily":
            ledger = DailyLedger(args.ledger) if args.ledger else None
            task_ids = [t.strip() for t in (getattr(args, "tasks", "") or "").split(",") if t.strip()] or None
            out = DailyOrchestrator(ledger=ledger).run(engine, task_ids=task_ids, dry_run=args.dry_run)
        elif args.facility == "events":
            out = EventAutomationFacility().run(engine)
        elif args.facility == "story":
            out = StoryQuestFacility().step_once(engine)
        elif args.facility == "homestead":
            bp = HomesteadBlueprint.load(args.blueprint) if args.blueprint else starter_island_blueprint()
            out = HomesteadBuilderFacility(checkpoint_path=args.checkpoint).execute_batch(engine, bp, dry_run=args.dry_run)
        elif args.facility == "navigate":
            target = (getattr(args, "target", "") or "格连").strip()
            cat = (getattr(args, "category", "") or "友邻").strip()
            open_dlg = "#" not in target
            out = MapBeaconNavigator().walk_to_target(engine, target, category=cat, open_dialogue=open_dlg).to_dict()
        elif args.facility == "talk":
            target = (getattr(args, "target", "") or "莫白").strip()
            prefs = (
                "感想", "收获", "作物", "收购", "旅行", "星海", "准备", "生态",
                "烹饪", "料理", "友邻", "亲密", "定居", "种植", "水稻", "聊聊", "聊",
            )
            default_quests = {
                "云果": ("云果的种植小课堂", "故事备忘"),
                "墨尔斯": ("生态屋建成", "故事备忘"),
                "格连": ("专业收购作物", "故事备忘"),
                "艾莎莎尼": ("旅行的准备", "故事备忘"),
            }
            q_title, q_tab = default_quests.get(target, ("", "故事备忘"))
            out = AutonomousPlayerAgent().talk_and_complete_npc_quest(
                engine, target, prefer_keywords=prefs, quest_title=q_title, quest_tab=q_tab
            )
        elif args.facility == "merchant":
            goal = (getattr(args, "goal", "") or "sell_creatures").strip()
            merchant_name = (getattr(args, "target", "") or "格连").strip()
            count = int(getattr(args, "count", 10) or 10)
            fac = MerchantAndShopFacility()
            if goal == "high_price_furniture":
                out = fac.inspect_high_price_furniture(engine, merchant_name=merchant_name).to_dict()
            else:
                out = fac.sell_category_items(engine, category="生物", max_count=count, merchant_name=merchant_name).to_dict()
        elif args.facility == "farming":
            ledger = DailyLedger(args.ledger) if args.ledger else None
            fac = FarmingFacility()
            wentian_before = fac.inspect_and_claim_wentian(engine, ledger=ledger)
            nearby = fac.interact_nearby_farm_plots(engine, max_actions=45, spiral_sweep=True)
            wentian_after = fac.inspect_and_claim_wentian(engine, ledger=ledger)
            out = {
                "ok": bool(wentian_after.get("ok")),
                "wentian_before": wentian_before,
                "nearby_plots": nearby,
                "wentian": wentian_after,
            }
        elif args.facility == "autopilot":
            ledger = DailyLedger(args.ledger) if args.ledger else None
            max_goals = int(getattr(args, "max_goals", 3) or 3)
            include_daily = bool(getattr(args, "include_daily", False))
            out = AutonomousPlayerAgent().run_autopilot(
                engine, max_goals=max_goals, include_daily=include_daily, ledger=ledger
            )
        else:
            out = {"ok": False, "state": "unknown_facility"}

        payload = {
            "action": "run-facility",
            "facility": args.facility,
            "transport": backend.capabilities.backend,
            "screencap_method": cap_name,
            "window": status,
            "result": out,
            "ok": bool(out.get("ok")),
        }
        blocked = bool(
            out.get("blocked_capability")
            or out.get("state") in ("blocked_capability", "navigation_blocked")
            or out.get("phase") == "blocked_capability"
        )
        _emit_result(payload, args.out)
        engine = None
        backend = None
        tasker = None
        res = None
        ctrl = None
        gc.collect()
        if payload["ok"]:
            return EXIT_OK
        return EXIT_YIELD if blocked else EXIT_FAIL


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="maapetit-headless", description="MaaPetit zero-focus-steal headless runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-tasks", help="List available tasks and background-safety flags")

    p_st = sub.add_parser("status", help="Read-only PetitPlanet window & UIPI check")
    p_st.add_argument("--out", type=Path, default=None)

    p_pr = sub.add_parser("probe", help="Read-only background FramePool/PrintWindow capture (+ optional OCR)")
    p_pr.add_argument("--out", type=Path, default=None)
    p_pr.add_argument("--ocr", action="store_true")

    p_cap = sub.add_parser("capabilities", help="Inspect verified input transport capabilities")
    p_cap.add_argument("--transport", default="win32_strict_bg", choices=["win32_strict_bg", "adb_touch"])
    p_cap.add_argument("--out", type=Path, default=None)

    p_obs = sub.add_parser("observe", help="Read-only 24-state screen classification + quest/HUD/badge telemetry")
    p_obs.add_argument("--transport", default="win32_strict_bg", choices=["win32_strict_bg", "adb_touch"])
    p_obs.add_argument("--adb-path", default="")
    p_obs.add_argument("--adb-serial", default="auto")
    p_obs.add_argument("--adb-server-port", type=int, default=None)
    p_obs.add_argument("--mumu-path", default="")
    p_obs.add_argument("--mumu-index", type=int, default=None)
    p_obs.add_argument("--out", type=Path, default=None)

    p_pd = sub.add_parser("plan-daily", help="Build T0/T1/T2 daily routine plan for the selected backend")
    p_pd.add_argument("--transport", default="win32_strict_bg", choices=["win32_strict_bg", "adb_touch"])
    p_pd.add_argument("--ledger", type=Path, default=None)
    p_pd.add_argument("--out", type=Path, default=None)

    p_ps = sub.add_parser("plan-story", help="Observe current HUD quest and generate story state-machine plan")
    p_ps.add_argument("--transport", default="win32_strict_bg", choices=["win32_strict_bg", "adb_touch"])
    p_ps.add_argument("--adb-path", default="")
    p_ps.add_argument("--adb-serial", default="auto")
    p_ps.add_argument("--adb-server-port", type=int, default=None)
    p_ps.add_argument("--mumu-path", default="")
    p_ps.add_argument("--mumu-index", type=int, default=None)
    p_ps.add_argument("--out", type=Path, default=None)

    p_ph = sub.add_parser("plan-homestead", help="Validate custom homestead blueprint and generate BOM/build plan")
    p_ph.add_argument("--blueprint", type=Path, default=None)
    p_ph.add_argument("--inventory", type=Path, default=None)
    p_ph.add_argument("--checkpoint", type=Path, default=None)
    p_ph.add_argument("--transport", default="adb_touch", choices=["win32_strict_bg", "adb_touch"])
    p_ph.add_argument("--out", type=Path, default=None)

    p_exp = sub.add_parser("export-starter-blueprint", help="Export starter full-island homestead blueprint JSON")
    p_exp.add_argument("--out-file", type=Path, required=True)

    p_rf = sub.add_parser("run-facility", help="Run a high-level facility (daily/events/story/homestead/navigate/talk/merchant/farming/autopilot) via state machine")
    p_rf.add_argument("--facility", required=True, choices=["daily", "events", "story", "homestead", "navigate", "talk", "merchant", "farming", "autopilot"])
    p_rf.add_argument("--transport", default="win32_strict_bg", choices=["win32_strict_bg", "adb_touch"])
    p_rf.add_argument("--adb-path", default="")
    p_rf.add_argument("--adb-serial", default="auto")
    p_rf.add_argument("--adb-server-port", type=int, default=None)
    p_rf.add_argument("--mumu-path", default="")
    p_rf.add_argument("--mumu-index", type=int, default=None)
    p_rf.add_argument("--blueprint", type=Path, default=None)
    p_rf.add_argument("--ledger", type=Path, default=None)
    p_rf.add_argument("--checkpoint", type=Path, default=None)
    p_rf.add_argument("--tasks", default="", help="Optional comma-separated daily task_ids subset")
    p_rf.add_argument("--target", default="", help="Target NPC/facility name for navigate/merchant (e.g. 格连/莫白)")
    p_rf.add_argument("--category", default="友邻", help="Map tab category for navigate (友邻|设施|房屋)")
    p_rf.add_argument("--goal", default="sell_creatures", help="Merchant goal (sell_creatures|high_price_furniture)")
    p_rf.add_argument("--count", type=int, default=10, help="Max item count for merchant selling")
    p_rf.add_argument("--max-goals", type=int, default=3, help="Max actionable quests executed per autopilot run")
    p_rf.add_argument("--include-daily", action="store_true", help="Run zero-spend daily claims (mail/events/footprints) before autopilot quests")
    p_rf.add_argument("--dry-run", action="store_true")
    p_rf.add_argument("--out", type=Path, default=None)

    p_run = sub.add_parser("run", help="Run a task in strict zero-focus-steal background mode")
    p_run.add_argument("--task", required=True, choices=sorted(TASKS))
    p_run.add_argument("--out", type=Path, default=None)
    p_run.add_argument("--timeout", type=int, default=300)
    p_run.add_argument("--param", default="", help="JSON object passed as custom_action_param for the task entry")
    p_run.add_argument("--param-file", type=Path, default=None, help="Path to JSON file for custom_action_param")
    p_run.add_argument("--display", default="Windowed16x9", choices=["Windowed16x9", "Fullscreen16x10"])
    return ap


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = build_parser().parse_args(argv)
    if args.cmd == "list-tasks":
        return cmd_list_tasks(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "probe":
        return cmd_probe(args)
    if args.cmd == "capabilities":
        return cmd_capabilities(args)
    if args.cmd == "observe":
        return cmd_observe(args)
    if args.cmd == "plan-daily":
        return cmd_plan_daily(args)
    if args.cmd == "plan-story":
        return cmd_plan_story(args)
    if args.cmd == "plan-homestead":
        return cmd_plan_homestead(args)
    if args.cmd == "export-starter-blueprint":
        return cmd_export_starter_blueprint(args)
    if args.cmd == "run-facility":
        return cmd_run_facility(args)
    if args.cmd == "run":
        return cmd_run(args)
    return EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
