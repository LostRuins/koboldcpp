#!/usr/bin/env python3
#-*- coding: utf-8 -*-

# KoboldCpp is an easy-to-use AI text-generation software for GGML models.
# It's a single self contained distributable from Concedo, that builds off llama.cpp,
# and adds a versatile Kobold API endpoint, additional format support,
# backward compatibility, as well as a fancy UI with persistent stories,
# editing tools, save formats, memory, world info, author's note, characters,
# scenarios and everything Kobold and KoboldAI Lite have to offer.

import os
try:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID" # try set GPU to PCI order first thing
except Exception:
    pass
import copy
import ctypes
import multiprocessing
import math
import re
import argparse
import platform
import base64
import struct
import json
import sys
import http.client
import http.server
import ssl
import time
import asyncio
import socket
import threading
import html
import random
import hashlib
import urllib.parse
import urllib.request
import shlex
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

# Optional automatic context management (generic, frontend-agnostic).
from context_management_koboldcpp import (
    KoboldCppContextManagement,
    make_native_compaction_generator,
)
from mcp_capabilities import MCPCapabilityRegistry, MCPConfigurationError, MCPCapabilityError
from stream_write_retry import StreamWriteRetryMixin
from generation_recovery import GenerationRecoveryStore
import shutil
import subprocess
import tempfile
import gzip
import zlib
import queue

# constants
num_server_threads = 40
sampler_order_max = 7
tensor_split_max = 16
images_max = 64
audio_max = 64
bias_min_value = -100.0
bias_max_value = 100.0
logprobs_max = 10
default_draft_amount = 4
default_ttsmaxlen = 8192
default_embeddingsmaxctx = 4096
default_visionmaxres = 1024
tools_max_temperature = 1.0 #chat requests with tools are clamped to this temperature; the horde worker declares it as a limit
net_save_slots = 20
savestate_limit_default = 5
savestate_limit = 0 #savestate slots start at 0, only set when load model
default_vae_tile_threshold = 512
default_sdvaedevice = 'main'
default_sdclipdevice = 'CPU'
default_native_ctx = 16384
default_genlen = 2048
default_autoswap_threshold = 256
overridekv_max = 16
default_autofit_padding = 1024
lora_filenames_max = 10
queue_concurrent_limit = 10
swa_padding_default = 0
default_reqtimeout = 600 # 10 min default
default_maxctx = 16384


class RequestBodyEncodingError(ValueError):
    pass


class RequestBodyTooLargeError(ValueError):
    pass


def decode_request_body(body, content_encoding, max_size):
    """Decode HTTP Content-Encoding values while bounding expanded payload size."""
    encodings = [encoding.strip().lower() for encoding in (content_encoding or "").split(",") if encoding.strip()]
    decoded = body
    for encoding in reversed(encodings):
        if encoding == "identity":
            continue
        if encoding in ("gzip", "x-gzip"):
            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif encoding == "deflate":
            decompressor = zlib.decompressobj()
        else:
            raise RequestBodyEncodingError(f"Unsupported Content-Encoding: {encoding}")

        try:
            decoded = decompressor.decompress(decoded, max_size + 1)
            if len(decoded) > max_size:
                raise RequestBodyTooLargeError(f"Decompressed request body exceeds {max_size} bytes")
            decoded += decompressor.flush(max_size + 1 - len(decoded))
        except RequestBodyTooLargeError:
            raise
        except zlib.error as e:
            raise RequestBodyEncodingError(f"Invalid {encoding} request body: {e}") from e

        if len(decoded) > max_size:
            raise RequestBodyTooLargeError(f"Decompressed request body exceeds {max_size} bytes")
        if not decompressor.eof or decompressor.unused_data:
            raise RequestBodyEncodingError(f"Invalid {encoding} request body")
    return decoded

def parse_reqtimeout(value):
    try:
        timeout = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a valid integer")
    if timeout < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return timeout or default_reqtimeout

# abuse prevention
stop_token_max = 256
ban_token_max = 768
logit_bias_max = 512
dry_seq_break_max = 128
extra_images_max = 4 # for kontext/qwen img

# global vars
KcppVersion = "1.125.1"
showdebug = True
kcpp_instance = None #global running instance
global_memory = {"tunnel_url": "", "restart_target":"", "input_to_exit":False, "load_complete":False, "restart_override_base_config":"", "last_active_timestamp":datetime.now(), "triggered_sleeping":False, "current_model":"initial_model", "base_config":"", "swapReqType": None, "loadedReqTypes": [], "autoswapmode": False}
using_gui_launcher = False
cli_arg_overrides = set()

handle = None
common_backend_handle = None
backend_variant_handle = None
dll_directory_handles = []
friendlymodelname = "inactive"
friendlysdmodelname = "inactive"
friendlyembeddingsmodelname = "inactive"
autoswapmode = False
textName = None
sttName = None
ttsName = None
embedName = None
musicName = None
imageName = None
mmprojName = None
lastgeneratedcomfyimg = b''
lastgeneratedcachedpayload = b''
lastgeneratedcachedpayloadkey = ''
currgenimgkey = ''
image_recovery_lock = threading.Lock()
sdcpp_current_job = None
sdcpp_last_job = None
lastuploadedcomfyimg = b''
fullsdmodelpath = ""  #if empty, it's not initialized
password = "" #if empty, no auth key required
fullwhispermodelpath = "" #if empty, it's not initialized
ttsmodelpath = "" #if empty, not initialized
embeddingsmodelpath = "" #if empty, not initialized
musicllmmodelpath = "" #if empty, not initialized
musicdiffusionmodelpath = "" #if empty, not initialized
imglora_preload = []   # all preloaded LoRAs
imglora_bypath = {}    # len(imglora_bypath) == 0 <==> static loras
imglora_name2path = {}
imglora_cached = True
imglora_initial_fixed = True
maxctx = default_maxctx
maxhordectx = 0 #set to whatever maxctx is if 0
maxhordelen = default_genlen
modelbusy = threading.Lock()

# Opt-in Vulkan device-loss recovery. A Vulkan device-loss error invalidates the
# native backend context; recovery therefore uses a clean KoboldCpp process
# restart (and model reload), rather than calling load_model() on a poisoned
# native context. The retry interval is intentionally fixed at one minute.
DEVICE_LOSS_RECOVERY_INTERVAL_SECONDS = 60
device_loss_recovery_lock = threading.RLock()
device_loss_recovery_wakeup = threading.Event()
device_loss_recovery_worker_started = False
device_loss_recovery_retry_active = False
# Native llama.cpp/ggml errors are often caught inside the C++ wrapper and
# returned as a failed generation result instead of crossing the ctypes
# boundary as a Python exception. Keep callback objects alive for the process
# lifetime and chain the existing native log callbacks so normal logging is
# unchanged.
device_loss_recovery_log_callbacks = []
device_loss_recovery_log_sources = set()
device_loss_native_log_tails = {}
DEVICE_LOSS_NATIVE_LOG_CALLBACK = ctypes.CFUNCTYPE(
    None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p
)
device_loss_recovery_state = {
    "enabled": os.environ.get("KCPP_DEVICE_LOSS_RECOVERY", "0").strip().lower() in ("1", "true", "yes", "on"),
    "supported": False,
    "status": "disabled",
    "message": "Automatic Vulkan device-loss recovery is disabled.",
    "pending": False,
    "detected_at": None,
    "next_attempt_at": None,
    "last_attempt_at": None,
    "last_scan_devices": [],
    "attempt_count": 0,
    "last_error": "",
}

def _device_loss_recovery_supported():
    """Recovery is specifically for the Vulkan backend, not CUDA/CPU."""
    try:
        return args is not None and getattr(args, "usevulkan", None) is not None
    except Exception:
        return False

def _device_loss_recovery_status_payload():
    with device_loss_recovery_lock:
        payload = dict(device_loss_recovery_state)
        payload["native_log_monitors"] = sorted(device_loss_recovery_log_sources)
    payload["supported"] = _device_loss_recovery_supported()
    payload["retry_interval_seconds"] = DEVICE_LOSS_RECOVERY_INTERVAL_SECONDS
    return payload


DEVICE_RECOVERY_LAUNCH_STATE_ENV = "KCPP_DEVICE_RECOVERY_STATE"
DEVICE_RECOVERY_LAUNCH_STATE_VERSION = 1

def _device_loss_recovery_state_directory():
    """Return a per-user directory for short-lived restart handoff snapshots."""
    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        root = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(root, "KoboldCpp", "DeviceRecovery")

def _device_loss_recovery_json_value(value, field_name="args"):
    """Convert an argparse value to JSON without silently losing its type/value."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, argparse.Namespace):
        value = vars(value)
    if isinstance(value, dict):
        converted = {}
        for key, item in value.items():
            converted[str(key)] = _device_loss_recovery_json_value(item, f"{field_name}.{key}")
        return converted
    if isinstance(value, (list, tuple)):
        return [_device_loss_recovery_json_value(item, f"{field_name}[]") for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [_device_loss_recovery_json_value(item, f"{field_name}[]") for item in value]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
    raise TypeError(f"Cannot preserve launch argument {field_name}: unsupported value type {type(value).__name__}")

def _device_loss_recovery_save_launch_state():
    """Persist the fully resolved runtime args before replacing this process.

    In GUI-launcher mode sys.argv often contains no selected model/config. The
    resolved argparse namespace does contain the effective model and settings;
    preserving it prevents recovery from returning to model-selection UI.
    """
    current_args = globals().get("args")
    if not isinstance(current_args, argparse.Namespace):
        raise RuntimeError("Resolved KoboldCpp launch arguments are unavailable")
    args_snapshot = _device_loss_recovery_json_value(vars(current_args), "args")
    payload = {
        "version": DEVICE_RECOVERY_LAUNCH_STATE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "script": os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else os.path.abspath(__file__),
        "gui_launcher": bool(using_gui_launcher),
        "args": args_snapshot,
    }
    state_dir = _device_loss_recovery_state_directory()
    os.makedirs(state_dir, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(state_dir, 0o700)
        except OSError:
            pass
    filename = f"launch-{os.getpid()}-{time.time_ns()}.json"
    final_path = os.path.join(state_dir, filename)
    fd, temp_path = tempfile.mkstemp(prefix=".launch-", suffix=".tmp", dir=state_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name != "nt":
            try:
                os.chmod(temp_path, 0o600)
            except OSError:
                pass
        os.replace(temp_path, final_path)
    except Exception:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise
    print(
        "[Device Recovery] Saved effective launch configuration "
        f"(model={getattr(current_args, 'model_param', None) or getattr(current_args, 'model', None) or 'no text model'}, "
        f"backend={'Vulkan' if getattr(current_args, 'usevulkan', None) is not None else 'non-Vulkan'}, "
        f"context={getattr(current_args, 'contextsize', 'unknown')}) to per-user recovery state.",
        flush=True,
    )
    return final_path

def _device_loss_recovery_restore_launch_state(launch_args, state_path):
    """Restore the pre-loss effective args before normal startup can show a GUI."""
    expected_dir = os.path.realpath(_device_loss_recovery_state_directory())
    actual_path = os.path.realpath(os.path.abspath(state_path))
    try:
        if os.path.commonpath([expected_dir, actual_path]) != expected_dir:
            raise ValueError("Recovery state path is outside the KoboldCpp per-user recovery directory")
    except ValueError:
        raise ValueError("Recovery state path is invalid")
    if not os.path.isfile(actual_path):
        raise FileNotFoundError(f"Recovery launch state not found: {actual_path}")
    if os.path.getsize(actual_path) > 4 * 1024 * 1024:
        raise ValueError("Recovery launch state exceeds the 4 MiB safety limit")
    with open(actual_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or payload.get("version") != DEVICE_RECOVERY_LAUNCH_STATE_VERSION:
        raise ValueError("Unsupported or malformed recovery launch state")
    saved_args = payload.get("args")
    if not isinstance(saved_args, dict) or not saved_args:
        raise ValueError("Recovery launch state does not contain resolved arguments")
    # Restore every resolved setting, including values originating in the GUI
    # or a .kcpps config, rather than reconstructing only the original argv.
    for key, value in saved_args.items():
        if not isinstance(key, str) or not key or key.startswith("__"):
            continue
        setattr(launch_args, key, value)
    # The config has already been merged into saved_args. Re-reading it could
    # pick up changed values and override the exact runtime configuration.
    launch_args.config = None
    launch_args.showgui = False
    launch_args.skiplauncher = True
    launch_args.launch = None
    launch_args.device_recovery_restored = True
    global using_gui_launcher
    using_gui_launcher = bool(payload.get("gui_launcher", False))
    os.environ["KCPP_DEVICE_LOSS_RECOVERY"] = "1"
    os.environ["KCPP_DEVICE_LOSS_RECOVERY_RETRY"] = "1"
    os.environ.pop(DEVICE_RECOVERY_LAUNCH_STATE_ENV, None)
    model_value = getattr(launch_args, "model_param", None) or getattr(launch_args, "model", None) or "no text model"
    print(
        "[Device Recovery] Restored effective launch configuration; "
        f"model={model_value}, backend=Vulkan, context={getattr(launch_args, 'contextsize', 'unknown')}. "
        "GUI model selection is suppressed for this recovery launch.",
        flush=True,
    )
    try:
        os.unlink(actual_path)
    except OSError as exc:
        print(f"[Device Recovery] Could not remove consumed launch-state file: {exc}", flush=True)
    return launch_args

def _device_loss_recovery_set_enabled(enabled):
    """Apply the UI preference to this process and preserve it across recovery restarts."""
    enabled = bool(enabled)
    supported = _device_loss_recovery_supported()
    if enabled and not supported:
        with device_loss_recovery_lock:
            device_loss_recovery_state.update({
                "enabled": False,
                "supported": False,
                "status": "unsupported",
                "message": "This KoboldCpp instance is not using the Vulkan backend; device-loss recovery is unavailable.",
                "pending": False,
                "next_attempt_at": None,
            })
        os.environ.pop("KCPP_DEVICE_LOSS_RECOVERY", None)
        os.environ.pop("KCPP_DEVICE_LOSS_RECOVERY_RETRY", None)
        try:
            if global_memory is not None and hasattr(global_memory, "__setitem__"):
                global_memory["device_loss_recovery_enabled"] = False
                global_memory["device_loss_recovery_retry"] = False
        except Exception:
            pass
        return _device_loss_recovery_status_payload()

    with device_loss_recovery_lock:
        device_loss_recovery_state["enabled"] = enabled
        device_loss_recovery_state["supported"] = supported
        if not enabled:
            device_loss_recovery_state.update({
                "status": "disabled",
                "message": "Automatic Vulkan device-loss recovery is disabled.",
                "pending": False,
                "next_attempt_at": None,
            })
            os.environ.pop("KCPP_DEVICE_LOSS_RECOVERY", None)
            os.environ.pop("KCPP_DEVICE_LOSS_RECOVERY_RETRY", None)
        else:
            os.environ["KCPP_DEVICE_LOSS_RECOVERY"] = "1"
            if not device_loss_recovery_state.get("pending"):
                device_loss_recovery_state.update({
                    "status": "armed",
                    "message": "Automatic Vulkan device-loss recovery is armed. A clean reload will be attempted after a device-loss error.",
                })
    try:
        if global_memory is not None and hasattr(global_memory, "__setitem__"):
            global_memory["device_loss_recovery_enabled"] = enabled
            if not enabled:
                global_memory["device_loss_recovery_retry"] = False
    except Exception:
        pass
    device_loss_recovery_wakeup.set()
    return _device_loss_recovery_status_payload()

def _is_vulkan_device_lost_error(error):
    """Recognize Vulkan device-loss exceptions and native backend log lines."""
    message = str(error or "").lower()
    if "errordevicelost" in message:
        return True
    if "device lost on vulkan" in message:
        return True
    if "ggml_vulkan" in message and "device" in message and "lost" in message:
        return True
    return "vk::" in message and "device" in message and "lost" in message

def _device_loss_recovery_process_native_log(message, source="native"):
    """Inspect native llama/ggml log text without replacing its existing logger."""
    if not message:
        return False
    text = str(message)
    # Native callbacks may split a diagnostic across adjacent log records.
    # Retain only the immediately preceding fragment per callback source; do
    # not mix interleaved llama and ggml messages or stale log traffic.
    with device_loss_recovery_lock:
        previous_fragment = device_loss_native_log_tails.get(source, "")
        combined = (previous_fragment + "\n" + text)[-2048:]
        device_loss_native_log_tails[source] = text[-1024:]
        if _is_vulkan_device_lost_error(text) or _is_vulkan_device_lost_error(combined):
            device_loss_recovery_state["last_native_log_source"] = str(source)
            device_loss_recovery_state["last_native_log"] = text[-1500:]
            detected = True
        else:
            detected = False
    if detected:
        print(f"[Device Recovery] Native Vulkan device-loss log detected ({source}): {text.strip()[:500]}", flush=True)
        _device_loss_recovery_schedule(combined[-1500:])
    return detected

def _device_loss_recovery_install_log_callback(library, getter_name, setter_name, source):
    """Chain an existing ggml/llama C logger and inspect its messages."""
    getter = getattr(library, getter_name, None)
    setter = getattr(library, setter_name, None)
    if getter is None or setter is None:
        return False
    try:
        user_data = ctypes.c_void_p()
        getter.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        getter.restype = ctypes.c_void_p
        previous_address = getter(ctypes.byref(user_data))
        previous_callback = (
            ctypes.cast(previous_address, DEVICE_LOSS_NATIVE_LOG_CALLBACK)
            if previous_address else None
        )
        previous_user_data = ctypes.c_void_p(user_data.value) if user_data.value else None

        def chained_callback(level, message, _our_user_data):
            try:
                if isinstance(message, bytes):
                    decoded = message.decode("utf-8", "replace")
                elif message:
                    decoded = ctypes.string_at(message).decode("utf-8", "replace")
                else:
                    decoded = ""
            except Exception:
                decoded = ""
            # Preserve the DLL's previous logging behavior and destination.
            # Isolate forwarding failures so they cannot suppress detection.
            try:
                if previous_callback is not None:
                    previous_callback(level, message, previous_user_data)
                elif decoded:
                    # Some builds expose a getter before installing a custom
                    # callback. Preserve visibility if that getter returns NULL.
                    sys.stderr.write(decoded)
                    sys.stderr.flush()
            except Exception:
                pass
            try:
                _device_loss_recovery_process_native_log(decoded, source)
            except Exception:
                # Logging callbacks must never propagate Python exceptions
                # through a native C/C++ logging boundary.
                pass

        callback = DEVICE_LOSS_NATIVE_LOG_CALLBACK(chained_callback)
        setter.argtypes = [DEVICE_LOSS_NATIVE_LOG_CALLBACK, ctypes.c_void_p]
        setter.restype = None
        setter(callback, None)
        device_loss_recovery_log_callbacks.append(callback)
        device_loss_recovery_log_sources.add(source)
        print(f"[Device Recovery] Native {source} log monitor installed.", flush=True)
        return True
    except Exception as exc:
        print(f"[Device Recovery] Could not install native {source} log monitor: {type(exc).__name__}: {exc}", flush=True)
        return False

def _device_loss_recovery_install_log_monitors():
    """Install non-invasive chained monitors for llama and Vulkan ggml logs."""
    libraries = []
    # In the common-library layout, llama logs come from koboldcpp_common.dll
    # and Vulkan/ggml logs come from the selected backend DLL.
    for library, label in (
        (globals().get("handle"), "common"),
        (globals().get("backend_variant_handle"), "backend"),
        (globals().get("common_backend_handle"), "backend-forwarder"),
    ):
        if library is not None and all(library is not item[0] for item in libraries):
            libraries.append((library, label))

    installed = 0
    for library, label in libraries:
        if _device_loss_recovery_install_log_callback(
            library, "llama_log_get", "llama_log_set", f"llama/{label}"
        ):
            installed += 1
        if _device_loss_recovery_install_log_callback(
            library, "ggml_log_get", "ggml_log_set", f"ggml/{label}"
        ):
            installed += 1
    if not installed:
        print("[Device Recovery] WARNING: native log callbacks are unavailable; generation-time Vulkan device loss may not be detectable.", flush=True)
    return installed

def _device_loss_recovery_schedule(reason, force=False):
    """Schedule recovery only for a device-loss error or an explicit recovery retry."""
    global friendlymodelname
    if not force and not _is_vulkan_device_lost_error(reason):
        return False
    if not _device_loss_recovery_supported():
        return False
    with device_loss_recovery_lock:
        if not device_loss_recovery_state.get("enabled"):
            return False
        if not device_loss_recovery_state.get("pending"):
            now = time.time()
            # Do not advertise a model as ready while its Vulkan device context
            # has been lost; the clean reload will restore the real model name.
            friendlymodelname = "inactive"
            device_loss_recovery_state.update({
                "pending": True,
                "detected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "next_attempt_at": now + DEVICE_LOSS_RECOVERY_INTERVAL_SECONDS,
                "status": "waiting",
                "message": "Vulkan device loss detected. Waiting for active requests to drain; a device rescan and clean model reload will be attempted in 60 seconds.",
                "last_error": str(reason or "Vulkan device lost"),
            })
            print("[Device Recovery] Vulkan device loss detected; scheduled a clean rescan/reload in 60 seconds.", flush=True)
    device_loss_recovery_wakeup.set()
    return True

def _device_loss_recovery_rescan_vulkan():
    """Refresh the Vulkan device inventory before the clean process reload."""
    try:
        for index in range(len(VKDevicesNames)):
            VKDevicesNames[index] = ""
        for index in range(len(VKIsDGPU)):
            VKIsDGPU[index] = 0
        MaxMemory[0] = 0
        fetch_gpu_properties(False, True)
    except Exception as exc:
        print(f"[Device Recovery] Vulkan rescan reported: {type(exc).__name__}: {exc}", flush=True)
    devices = [str(name) for name in VKDevicesNames if name]
    with device_loss_recovery_lock:
        device_loss_recovery_state["last_scan_devices"] = devices
    print("[Device Recovery] Vulkan devices after rescan: " + (", ".join(devices) if devices else "none reported by vulkaninfo"), flush=True)
    return devices

def _device_loss_recovery_restart_backend():
    """Restart via the admin supervisor when present, otherwise replace this process."""
    os.environ["KCPP_DEVICE_LOSS_RECOVERY_RETRY"] = "1"
    if getattr(args, "admin", False) and global_memory is not None:
        try:
            global_memory["device_loss_recovery_retry"] = True
            current_model = global_memory.get("current_model") or "initial_model"
            if current_model == "unload_model":
                current_model = "initial_model"
            current_base = global_memory.get("base_config", "") or ""
            global_memory["restart_override_base_config"] = current_base
            global_memory["restart_target"] = current_model
            with device_loss_recovery_lock:
                device_loss_recovery_state.update({
                    "status": "restart_requested",
                    "message": "Vulkan devices rescanned. The KoboldCpp admin supervisor is restarting the current model.",
                    "pending": False,
                    "next_attempt_at": None,
                })
            print(f"[Device Recovery] Requested admin-supervisor restart of '{current_model}'.", flush=True)
            return
        except Exception as exc:
            print(f"[Device Recovery] Could not request supervisor restart: {exc}; falling back to process replacement.", flush=True)

    # Persist the fully resolved runtime configuration. When KoboldCpp was
    # launched through its GUI, sys.argv commonly contains no selected model
    # or GUI-selected config, so replaying sys.argv alone reopens model selection.
    state_path = _device_loss_recovery_save_launch_state()
    os.environ[DEVICE_RECOVERY_LAUNCH_STATE_ENV] = state_path
    os.environ["KCPP_DEVICE_LOSS_RECOVERY"] = "1"
    os.environ["KCPP_DEVICE_LOSS_RECOVERY_RETRY"] = "1"

    # KoboldCpp sets this variable itself for explicit device selections. Clear
    # that stale enumeration so the next process can reapply the configured GPU
    # IDs against the newly enumerated Vulkan device list. User launch options
    # (args.usevulkan / --device) remain unchanged.
    if _device_loss_recovery_supported():
        os.environ.pop("GGML_VK_VISIBLE_DEVICES", None)
    executable = sys.executable
    if getattr(sys, "frozen", False):
        command = [executable]
    else:
        script_path = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else os.path.abspath(__file__)
        command = [executable, script_path]
    with device_loss_recovery_lock:
        device_loss_recovery_state.update({
            "status": "restarting",
            "message": "Vulkan devices rescanned. Restarting KoboldCpp to recreate the native Vulkan context and reload the current model.",
            "pending": False,
            "next_attempt_at": None,
        })
    print("[Device Recovery] Replacing KoboldCpp process to recreate the Vulkan context and reload the model.", flush=True)
    print("[Device Recovery] The replacement will restore the saved effective model/configuration and suppress model-selection UI.", flush=True)
    os.execv(executable, command)

def _device_loss_recovery_worker():
    """Retry a clean rescan/reload at one-minute intervals until recovery succeeds."""
    while True:
        device_loss_recovery_wakeup.wait(timeout=1.0)
        device_loss_recovery_wakeup.clear()
        with device_loss_recovery_lock:
            enabled = bool(device_loss_recovery_state.get("enabled"))
            pending = bool(device_loss_recovery_state.get("pending"))
            next_attempt = device_loss_recovery_state.get("next_attempt_at")
        if not enabled or not pending:
            continue
        wait_seconds = max(0.0, float(next_attempt or 0.0) - time.time())
        if wait_seconds > 0:
            device_loss_recovery_wakeup.wait(timeout=min(wait_seconds, 1.0))
            continue
        if not modelbusy.acquire(False):
            with device_loss_recovery_lock:
                device_loss_recovery_state["next_attempt_at"] = time.time() + 5.0
                device_loss_recovery_state["status"] = "waiting_for_idle"
                device_loss_recovery_state["message"] = "Waiting for the active model request to finish before device recovery."
            continue
        restart_requested = False
        try:
            with batched_cond:
                active_requests = int((global_memory or {}).get("active_requests", 0) or 0) if global_memory is not None else 0
                batch_active = int(batched_request_runner_count or 0) > 0
            if active_requests > 0 or batch_active:
                with device_loss_recovery_lock:
                    device_loss_recovery_state["next_attempt_at"] = time.time() + 5.0
                    device_loss_recovery_state["status"] = "waiting_for_idle"
                    device_loss_recovery_state["message"] = "Waiting for queued or batched requests to finish before device recovery."
                continue
            with device_loss_recovery_lock:
                if not device_loss_recovery_state.get("enabled") or not device_loss_recovery_state.get("pending"):
                    continue
                device_loss_recovery_state["status"] = "scanning"
                device_loss_recovery_state["message"] = "Rescanning Vulkan devices before restarting the model backend."
                device_loss_recovery_state["last_attempt_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                device_loss_recovery_state["attempt_count"] = int(device_loss_recovery_state.get("attempt_count", 0)) + 1
            available_devices = _device_loss_recovery_rescan_vulkan()
            if not available_devices:
                # Avoid restarting the complete backend every minute while the
                # physical GPU is still absent. Keep the HTTP/API process alive
                # and retry enumeration on the next one-minute interval.
                with device_loss_recovery_lock:
                    device_loss_recovery_state.update({
                        "status": "waiting_for_device",
                        "message": "No Vulkan devices are currently visible. KoboldCpp remains online without a loaded model and will rescan devices again in 60 seconds.",
                        "pending": True,
                        "next_attempt_at": time.time() + DEVICE_LOSS_RECOVERY_INTERVAL_SECONDS,
                    })
                print("[Device Recovery] No Vulkan devices found; keeping the backend online and retrying the scan in 60 seconds.", flush=True)
                continue
            _device_loss_recovery_restart_backend()
            restart_requested = True
        except Exception as exc:
            with device_loss_recovery_lock:
                device_loss_recovery_state.update({
                    "status": "retry_wait",
                    "message": f"Device recovery attempt failed; retrying in 60 seconds: {type(exc).__name__}: {exc}",
                    "pending": True,
                    "next_attempt_at": time.time() + DEVICE_LOSS_RECOVERY_INTERVAL_SECONDS,
                    "last_error": f"{type(exc).__name__}: {exc}",
                })
            print(f"[Device Recovery] Recovery attempt failed: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if not restart_requested:
                try:
                    modelbusy.release()
                except RuntimeError:
                    pass

def _device_loss_recovery_start_worker():
    global device_loss_recovery_worker_started
    with device_loss_recovery_lock:
        if device_loss_recovery_worker_started:
            return
        device_loss_recovery_worker_started = True
    threading.Thread(target=_device_loss_recovery_worker, daemon=True, name="KoboldCpp-Device-Recovery").start()

def _mcp_connections_snapshot():
    """Return a stable snapshot of the existing MCP connections."""
    with mcp_lock:
        return list(mcp_connections)


def _mcp_capability_tool_call(server_name, tool_name, arguments):
    """Invoke one exact server/tool route without holding the catalog lock."""
    selected_client = None
    with mcp_lock:
        for conn in mcp_connections:
            if str(conn.get("name", "")) == str(server_name):
                if any(isinstance(tool, dict) and tool.get("name") == tool_name for tool in conn.get("tools", [])):
                    selected_client = conn.get("client")
                    break
    if selected_client is None:
        raise RuntimeError(f"MCP route is unavailable: {server_name}::{tool_name}")
    return selected_client.send({
        "jsonrpc": "2.0",
        "id": random.randint(1000000, 999999999),
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    })


def _decode_capability_result(value):
    """Unwrap an MCP tools/call response while preserving provider errors."""
    if not isinstance(value, dict):
        return {"status": "failed", "error": "MCP provider returned a non-object result."}
    if value.get("error"):
        return {"status": "failed", "error": str(value["error"].get("message", value["error"]))}
    result = value.get("result", value)
    if not isinstance(result, dict):
        return {"status": "failed", "error": "MCP provider returned an invalid result object."}
    if result.get("isError"):
        texts = [item.get("text", "") for item in result.get("content", []) if isinstance(item, dict)]
        return {"status": "failed", "error": "\n".join(texts) or "MCP tool reported an error."}
    for item in result.get("content", []) if isinstance(result.get("content"), list) else []:
        if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
            try:
                parsed = json.loads(item["text"])
                return parsed if isinstance(parsed, dict) else {"status": "completed", "result": parsed}
            except json.JSONDecodeError:
                return {"status": "completed", "text": item["text"]}
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    return {"status": "completed", "result": result}


# The registry extends the MCP connections already owned by KoboldCpp. It is
# open-world: mappings are optional hints, never an allow-list.
mcp_capability_registry = MCPCapabilityRegistry(_mcp_connections_snapshot, _mcp_capability_tool_call)


def _invoke_optional_capability(capability_name, arguments):
    if not mcp_capability_registry.configured(capability_name):
        return {"status": "not_configured", "capability": capability_name}
    try:
        envelope = mcp_capability_registry.invoke_capability(capability_name, arguments)
        return _decode_capability_result(envelope.get("result"))
    except Exception as exc:
        return {"status": "failed", "capability": capability_name, "error": str(exc)}


def _external_archive_hook(payload):
    return _invoke_optional_capability("conversation.archive", payload)


def _external_persist_hook(payload):
    return _invoke_optional_capability("compaction.persist", payload)


def _external_context_policy():
    policy = mcp_capability_registry.context_management_policy()
    policy["archiveCapabilityConfigured"] = mcp_capability_registry.configured("conversation.archive")
    policy["persistCapabilityConfigured"] = mcp_capability_registry.configured("compaction.persist")
    return policy


generation_recovery_store = GenerationRecoveryStore()

context_management = KoboldCppContextManagement(
    model_lock=modelbusy,
    external_archive=_external_archive_hook,
    external_persist=_external_persist_hook,
    external_policy=_external_context_policy,
)
token_count_lock = threading.Lock()
detokenize_lock = threading.Lock()
batched_lock = threading.Lock()
batched_cond = threading.Condition(batched_lock)
batched_request_runner_count = 0 #incremented when a batched request is running, prevents all non-batched requests
requestsinqueue = 0
ratelimitlookup = {}
defaultport = 5001
showsamplerwarning = True
showmaxctxwarning = True
showusedmemwarning = True
showmultigpuwarning = True
session_kudos_earned = 0
session_jobs = 0
session_starttime = None
exitcounter = -1
punishcounter = 0 #causes a timeout if too many errors
rewardcounter = 0 #reduces error counts for successful jobs
totalgens = 0
currentusergenkey = "" #store a special key so polled streaming works even in with multiple users
pendingabortkey = "" #if an abort is received for the non-active request, remember it (at least 1) to cancel later
args = None #global args
runmode_untouched = True
modelfile_extracted_meta = None
calulated_gpu_overhead = 0 # may be populated at runtime, can also be missing if undetected
importvars_in_progress = False
has_multiplayer = False
has_audio_support = False
has_vision_support = False
has_whisper = False
cached_chat_template = None
cached_sd_info = {}
cached_sd_custom_sigmas = {}
cached_jinja_kwargs = None
savedata_obj = None
savedata_lock = threading.Lock()
mcp_connections = [] #every element is linked to one mcp source, contains obj {"client":obj, "tools":[]}
mcp_lock = threading.Lock()
mcp_reload_lock = threading.Lock()
mcp_reload_state_lock = threading.Lock()
mcp_reload_state = {
    "status": "idle", "message": "No backend MCP reload has been requested.",
    "started_at": None, "completed_at": None, "provider_count": 0,
    "tool_count": 0, "providers": [],
}
MCP_AGENT_LAUNCH_WAIT_SECONDS = 10
multiplayer_story_data_compressed = None #stores the full compressed story of the current multiplayer session
multiplayer_turn_major = 1 # to keep track of when a client needs to sync their stories
multiplayer_turn_minor = 1
multiplayer_dataformat = "" # used to tell what is the data payload in saved story. set by client
multiplayer_lastactive = {} # timestamp of last activity for each unique player
websearch_lastquery = ""
websearch_lastresponse = []
KOBOLDCPP_WEBSEARCH_MCP_TOOL_NAME = "koboldcpp_websearch"
preloaded_story = None
chatcompl_adapter = None
chatcompl_adapter_list = None #if using autoguess, will populate this will potential adapters
embedded_kailite = None
embedded_kailite_gz = None
embedded_kcpp_docs = None
embedded_kcpp_docs_gz = None
embedded_kcpp_sdui = None
embedded_kcpp_sdui_gz = None
embedded_lcpp_ui_gz = None
embedded_musicui = None
embedded_musicui_gz = None
preloaded_custom_jinja = ""
voicebank = {}
voice_transcript_cache = {}
voicelist = ["kobo","cheery","sleepy","shouty","chatty"]
sslvalid = False
nocertify = False
start_time = time.time()
last_req_time = time.time()
last_non_horde_req_time = time.time()
currfinishreason = None
zenity_recent_dir = os.getcwd()
zenity_permitted = True
default_rpc_port = 5551
thinkformats = [{"start":"<|channel|>analysis<|message|>","end":"<|start|>assistant<|channel|>final<|message|>"},
                {"start":" to=self<|message|>","end":"<|eom|><|start|>assistant"},
                {"start":"<think>","end":"</think>"},
                {"start":"<seed:think>","end":"</seed:think>"},
                {"start":"<|START_THINKING|>","end":"<|END_THINKING|>"},
                {"start":"<|channel>thought","end":"<channel|>"},
                {"start":"[THINK]","end":"[/THINK]"},
                {"start":"<|content_thinking|>","end":"<|end_message|>","shared_end":True}]
tool_call_pairs = [ #third element is optional str to match in chat template before we use this pair, fourth element is whether its stream-handleable
    ("<tool_call>", "</tool_call>", None, True), #qwen, glm
    ("<seed:tool_call>", "</seed:tool_call>", None, True), #seed oss
    ("<|tool_call_begin|>", "<|tool_call_end|>", None, True), #kimi
    ("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>", None, True), #deepseek
    ("<minimax:tool_call>", "</minimax:tool_call>", None, True), #minimax
    ("<|tool_call>", "<tool_call|>", None, True), #gemma4
    ("<|end|><|start|>assistant<|channel|>commentary to=", "", None, False), #gpt-oss
    ("<|tool_call_start|>", "<|tool_call_end|>", "CONTINUE_FINAL_MESSAGE_TAG", True), #lfm2.5
    ("<tool_calls>", "</tool_calls>", "[BEGIN FINAL RESPONSE]", True), #apriel
    ("<|START_ACTION|>", "<|END_ACTION|>", "<|START_OF_TURN_TOKEN|>", True), #cohere
    ("<atem:function_calls>", "</atem:function_calls>", "<|eom|>", True), #muse glimmer
    ("[TOOL_CALLS]", "", None, True), #devstral, mistral
]

address_header_formats = [
    {
        "required": ["<|start|>assistant", " to=", "<|message|>", "<|eom|>"],
        "pattern": r'(?s)(?:^|<\|start\|>assistant)\s*to=[^\s<]+<\|message\|>',
        "tail_start_pattern": r'(?:^|<\|start\|>assistant)\s*to=[^\s<]*$',
        "tail_message_pattern": r'(?:^|<\|start\|>assistant)\s*to=[^\s<]*',
        "tail_message_tag": "<|message|>",
    },
    {
        "required": ["<|message_model|>"],
        "markers": ["<|message_model|>", "<|content_text|>", "<|end_message|>"],
    },
]

def active_address_header_formats():
    global cached_chat_template
    tmpl = cached_chat_template or ""
    return [fmt for fmt in address_header_formats if all(item in tmpl for item in fmt["required"])]

def strip_address_headers(text):
    if not text:
        return text
    for fmt in active_address_header_formats():
        if fmt.get("pattern"):
            text = re.sub(fmt["pattern"], '', text)
        for marker in fmt.get("markers", []):
            text = text.replace(marker, '')
    return text

def split_address_header_tail(text, stream_done=False):
    if not text or stream_done:
        return text, ""
    tail = ""
    for fmt in active_address_header_formats():
        for marker in fmt.get("markers", []):
            for n in range(1, len(marker)):
                if text.endswith(marker[:n]) and n > len(tail):
                    tail = marker[:n]
        if not fmt.get("tail_start_pattern"):
            continue
        start_match = re.search(fmt["tail_start_pattern"], text)
        msg_tail = fmt["tail_message_tag"]
        for n in range(1, len(msg_tail)):
            prefix = msg_tail[:n]
            marker = re.search(fmt["tail_message_pattern"] + re.escape(prefix) + r'$', text)
            if marker and len(text[marker.start():]) > len(tail):
                tail = text[marker.start():]
        if start_match and len(text[start_match.start():]) > len(tail):
            tail = text[start_match.start():]
    if tail:
        return text[:-len(tail)], tail
    return text, ""

deprecated_keys = {
    "hordeconfig",
    "sdconfig",
    "noblas",
    "nommap",
    "pipelineparallel",
    "nopipelineparallel",
    "sdnotile",
    "sdt5xxl",
    "sdvaecpu",
    "sdclipgpu",
    "forceversion",
    "sdgendefaults",
    "flashattention",
    "useswa",
    "jinja_tools",
    "multiuser",
    "whispermodel",
}

saved_stdout = None
saved_stderr = None
saved_stdout_py = None
saved_stderr_py = None
stdout_nullfile = None
stdout_nullfile_py = None

CUDevices = ["0","1","2","3","All"]
CUDevicesNames = ["","","","",""]
VKDevicesNames = ["","","",""]
VKIsDGPU = [0,0,0,0]
MaxMemory = [0]
MaxFreeMemory = [0]

class logit_bias(ctypes.Structure):
    _fields_ = [("token_id", ctypes.c_int32),
                ("bias", ctypes.c_float)]

class token_count_outputs(ctypes.Structure):
    _fields_ = [("count", ctypes.c_int),
                ("ids", ctypes.POINTER(ctypes.c_int))]

class detokenize_inputs(ctypes.Structure):
    _fields_ = [("count", ctypes.c_int),
                ("ids", ctypes.POINTER(ctypes.c_int)),
                ("special", ctypes.c_bool)]

# returns top 5 logprobs per token
class logprob_item(ctypes.Structure):
     _fields_ = [("option_count", ctypes.c_int),
                ("selected_token", ctypes.c_char_p),
                ("selected_logprob", ctypes.c_float),
                ("selected_token_id", ctypes.c_int32),
                ("tokens", ctypes.c_char_p * logprobs_max),
                ("token_ids", ctypes.c_int32 * logprobs_max),
                ("logprobs", ctypes.POINTER(ctypes.c_float))]
class last_logprobs_outputs(ctypes.Structure):
    _fields_ = [("count", ctypes.c_int),
                ("logprob_items", ctypes.POINTER(logprob_item))]

class load_model_inputs(ctypes.Structure):
    _fields_ = [("threads", ctypes.c_int),
                ("blasthreads", ctypes.c_int),
                ("max_context_length", ctypes.c_int),
                ("low_vram", ctypes.c_bool),
                ("use_mmq", ctypes.c_bool),
                ("splitmode", ctypes.c_int),
                ("executable_path", ctypes.c_char_p),
                ("model_filename", ctypes.c_char_p),
                ("lora_filename", ctypes.c_char_p),
                ("draftmodel_filename", ctypes.c_char_p),
                ("draft_amount", ctypes.c_int),
                ("draft_gpulayers", ctypes.c_int),
                ("draft_gpusplit", ctypes.c_float * tensor_split_max),
                ("mmproj_filename", ctypes.c_char_p),
                ("mmproj_cpu", ctypes.c_bool),
                ("visionmaxres", ctypes.c_int),
                ("visionmintokens", ctypes.c_int),
                ("visionmaxtokens", ctypes.c_int),
                ("use_mmap", ctypes.c_bool),
                ("use_mlock", ctypes.c_bool),
                ("use_direct_io", ctypes.c_bool),
                ("no_host", ctypes.c_bool),
                ("use_mtp", ctypes.c_bool),
                ("use_smartcontext", ctypes.c_bool),
                ("use_contextshift", ctypes.c_bool),
                ("use_fastforward", ctypes.c_bool),
                ("kcpp_main_gpu", ctypes.c_int),
                ("batchsize", ctypes.c_int),
                ("ubatchsize", ctypes.c_int),
                ("autofit", ctypes.c_bool),
                ("autofit_tax_mb", ctypes.c_int),
                ("gpulayers", ctypes.c_int),
                ("rope_freq_scale", ctypes.c_float),
                ("rope_freq_base", ctypes.c_float),
                ("overridenativecontext", ctypes.c_int),
                ("moe_experts", ctypes.c_int),
                ("moecpu", ctypes.c_int),
                ("ffncpu", ctypes.c_int),
                ("no_bos_token", ctypes.c_bool),
                ("load_guidance", ctypes.c_bool),
                ("override_kv", ctypes.c_char_p * overridekv_max),
                ("override_tensors", ctypes.c_char_p),
                ("flash_attention", ctypes.c_bool),
                ("tensor_split", ctypes.c_float * tensor_split_max),
                ("quant_k", ctypes.c_int),
                ("quant_v", ctypes.c_int),
                ("check_slowness", ctypes.c_bool),
                ("jinja_template", ctypes.c_char_p),
                ("highpriority", ctypes.c_bool),
                ("prevent_swa", ctypes.c_bool),
                ("swa_padding", ctypes.c_int),
                ("smartcache", ctypes.c_bool),
                ("smartcacheslots", ctypes.c_int),
                ("lora_multiplier", ctypes.c_float),
                ("devices_override", ctypes.c_char_p),
                ("quiet", ctypes.c_bool),
                ("debugmode", ctypes.c_int),
                ("continuous_batching_slots", ctypes.c_int),
                ("rpc_mode", ctypes.c_int),
                ("rpc_targets", ctypes.c_char_p),
                ("lazy_mode", ctypes.c_int),
                ("moe_cache_mib", ctypes.c_int),
                ("parallel_total_context", ctypes.c_int),
                ("no_op_offload", ctypes.c_bool)]

class generation_inputs(ctypes.Structure):
    _fields_ = [("seed", ctypes.c_int),
                ("prompt", ctypes.c_char_p),
                ("memory", ctypes.c_char_p),
                ("negative_prompt", ctypes.c_char_p),
                ("guidance_scale", ctypes.c_float),
                ("images_len", ctypes.c_int),
                ("images", ctypes.POINTER(ctypes.c_char_p)),
                ("audio_len", ctypes.c_int),
                ("audio", ctypes.POINTER(ctypes.c_char_p)),
                ("max_context_length", ctypes.c_int),
                ("max_length", ctypes.c_int),
                ("temperature", ctypes.c_float),
                ("top_k", ctypes.c_int),
                ("top_a", ctypes.c_float),
                ("top_p", ctypes.c_float),
                ("min_p", ctypes.c_float),
                ("typical_p", ctypes.c_float),
                ("tfs", ctypes.c_float),
                ("nsigma", ctypes.c_float),
                ("rep_pen", ctypes.c_float),
                ("rep_pen_range", ctypes.c_int),
                ("rep_pen_slope", ctypes.c_float),
                ("presence_penalty", ctypes.c_float),
                ("mirostat", ctypes.c_int),
                ("mirostat_tau", ctypes.c_float),
                ("mirostat_eta", ctypes.c_float),
                ("xtc_threshold", ctypes.c_float),
                ("xtc_probability", ctypes.c_float),
                ("sampler_order", ctypes.c_int * sampler_order_max),
                ("sampler_len", ctypes.c_int),
                ("allow_eos_token", ctypes.c_bool),
                ("bypass_eos_token", ctypes.c_bool),
                ("tool_call_fix", ctypes.c_bool),
                ("render_special", ctypes.c_bool),
                ("stream_sse", ctypes.c_bool),
                ("grammar", ctypes.c_char_p),
                ("grammar_retain_state", ctypes.c_bool),
                ("dynatemp_range", ctypes.c_float),
                ("dynatemp_exponent", ctypes.c_float),
                ("smoothing_factor", ctypes.c_float),
                ("smoothing_curve", ctypes.c_float),
                ("adaptive_target", ctypes.c_float),
                ("adaptive_decay", ctypes.c_float),
                ("dry_multiplier", ctypes.c_float),
                ("dry_base", ctypes.c_float),
                ("dry_allowed_length", ctypes.c_int),
                ("dry_penalty_last_n", ctypes.c_int),
                ("dry_sequence_breakers_len", ctypes.c_int),
                ("dry_sequence_breakers", ctypes.POINTER(ctypes.c_char_p)),
                ("stop_sequence_len", ctypes.c_int),
                ("stop_sequence", ctypes.POINTER(ctypes.c_char_p)),
                ("logit_biases_len", ctypes.c_int),
                ("logit_biases", ctypes.POINTER(logit_bias)),
                ("banned_tokens_len", ctypes.c_int),
                ("banned_tokens", ctypes.POINTER(ctypes.c_char_p)),
                ("reasoning_budget", ctypes.c_int)]

class generation_outputs(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int),
                ("stopreason", ctypes.c_int),
                ("prompt_tokens", ctypes.c_int),
                ("completion_tokens", ctypes.c_int),
                ("text", ctypes.c_char_p)]

class sd_load_model_inputs(ctypes.Structure):
    _fields_ = [("model_filename", ctypes.c_char_p),
                ("executable_path", ctypes.c_char_p),
                ("backend", ctypes.c_char_p),
                ("threads", ctypes.c_int),
                ("quant", ctypes.c_int),
                ("flash_attention", ctypes.c_bool),
                ("params_backend", ctypes.c_char_p),
                ("use_mmap", ctypes.c_bool),
                ("conv_direct_mode", ctypes.c_char_p),
                ("taesd", ctypes.c_bool),
                ("tiled_vae_threshold", ctypes.c_int),
                ("llm_filename", ctypes.c_char_p),
                ("clip1_filename", ctypes.c_char_p),
                ("clip2_filename", ctypes.c_char_p),
                ("vae_filename", ctypes.c_char_p),
                ("audio_vae_filename", ctypes.c_char_p),
                ("lora_len", ctypes.c_int),
                ("lora_filenames", ctypes.POINTER(ctypes.c_char_p)),
                ("lora_multipliers", ctypes.POINTER(ctypes.c_float)),
                ("lora_apply_mode", ctypes.c_int),
                ("photomaker_filename", ctypes.c_char_p),
                ("upscaler_filename", ctypes.c_char_p),
                ("img_hard_limit", ctypes.c_int),
                ("img_soft_limit", ctypes.c_int),
                ("max_vram", ctypes.c_char_p),
                ("split_mode", ctypes.c_char_p),
                ("auto_fit", ctypes.c_bool),
                ("devices_override", ctypes.c_char_p),
                ("quiet", ctypes.c_bool),
                ("debugmode", ctypes.c_int)]

class sd_generation_inputs(ctypes.Structure):
    _fields_ = [("prompt", ctypes.c_char_p),
                ("negative_prompt", ctypes.c_char_p),
                ("init_images", ctypes.c_char_p),
                ("mask", ctypes.c_char_p),
                ("video_start_frame", ctypes.c_char_p),
                ("video_end_frame", ctypes.c_char_p),
                ("extra_images_len", ctypes.c_int),
                ("extra_images", ctypes.POINTER(ctypes.c_char_p)),
                ("ref_audios_len", ctypes.c_int),
                ("ref_audios", ctypes.POINTER(ctypes.c_char_p)),
                ("flip_mask", ctypes.c_bool),
                ("denoising_strength", ctypes.c_float),
                ("cfg_scale", ctypes.c_float),
                ("distilled_guidance", ctypes.c_float),
                ("shifted_timestep", ctypes.c_int),
                ("flow_shift", ctypes.c_float),
                ("sample_steps", ctypes.c_int),
                ("width", ctypes.c_int),
                ("height", ctypes.c_int),
                ("seed", ctypes.c_int),
                ("sample_method", ctypes.c_char_p),
                ("scheduler", ctypes.c_char_p),
                ("eta", ctypes.c_float),
                ("extra_sample_args", ctypes.c_char_p),
                ("ref_image_args", ctypes.c_char_p),
                ("clip_skip", ctypes.c_int),
                ("vid_req_frames", ctypes.c_int),
                ("vid_fps", ctypes.c_int),
                ("video_output_type", ctypes.c_int),
                ("remove_limits", ctypes.c_bool),
                ("circular_x", ctypes.c_bool),
                ("circular_y", ctypes.c_bool),
                ("cache_mode", ctypes.c_char_p),
                ("cache_options", ctypes.c_char_p),
                ("upscale", ctypes.c_bool),
                ("lora_len", ctypes.c_int),
                ("lora_filenames", ctypes.POINTER(ctypes.c_char_p)),
                ("lora_multipliers", ctypes.POINTER(ctypes.c_float)),
                ("custom_sigmas", ctypes.POINTER(ctypes.c_float)),
                ("custom_sigmas_count", ctypes.c_int)]

class sd_generation_outputs(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int),
                ("animated", ctypes.c_int),
                ("data", ctypes.c_char_p),
                ("data_extra", ctypes.c_char_p),
                ("final_frame", ctypes.c_char_p),
                ("info", ctypes.c_char_p)]

class sd_upscale_inputs(ctypes.Structure):
    _fields_ = [("init_images", ctypes.c_char_p),
                ("upscaling_resize", ctypes.c_int)]

class sd_info_outputs(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int),
                ("data", ctypes.c_char_p)]

class whisper_load_model_inputs(ctypes.Structure):
    _fields_ = [("model_filename", ctypes.c_char_p),
                ("aligner_filename", ctypes.c_char_p),
                ("executable_path", ctypes.c_char_p),
                ("kcpp_main_gpu", ctypes.c_int),
                ("devices_override", ctypes.c_char_p),
                ("quiet", ctypes.c_bool),
                ("debugmode", ctypes.c_int)]

class whisper_generation_inputs(ctypes.Structure):
    _fields_ = [("prompt", ctypes.c_char_p),
                ("audio_data", ctypes.c_char_p),
                ("suppress_non_speech", ctypes.c_bool),
                ("langcode", ctypes.c_char_p),
                ("audiocpp_extra_params_json", ctypes.c_char_p)]

class whisper_generation_outputs(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int),
                ("data", ctypes.c_char_p),
                ("metadata_json", ctypes.c_char_p)]

class tts_load_model_inputs(ctypes.Structure):
    _fields_ = [("threads", ctypes.c_int),
                ("ttc_model_filename", ctypes.c_char_p),
                ("cts_model_filename", ctypes.c_char_p),
                ("executable_path", ctypes.c_char_p),
                ("kcpp_main_gpu", ctypes.c_int),
                ("gpulayers", ctypes.c_int),
                ("flash_attention", ctypes.c_bool),
                ("ttsmaxlen", ctypes.c_int),
                ("devices_override", ctypes.c_char_p),
                ("quiet", ctypes.c_bool),
                ("debugmode", ctypes.c_int)]

class tts_generation_inputs(ctypes.Structure):
    _fields_ = [("prompt", ctypes.c_char_p),
                ("speaker_seed", ctypes.c_int),
                ("audio_seed", ctypes.c_int),
                ("custom_speaker_voice", ctypes.c_char_p),
                ("custom_speaker_text", ctypes.c_char_p),
                ("custom_speaker_data", ctypes.c_char_p),
                ("reference_audio", ctypes.c_char_p),
                ("speaker_instruction", ctypes.c_char_p),
                ("language", ctypes.c_char_p),
                ("use_mp3", ctypes.c_bool),
                ("reference_text", ctypes.c_char_p),
                ("audiocpp_extra_params_json", ctypes.c_char_p)]

class tts_generation_outputs(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int),
                ("data", ctypes.c_char_p)]

class embeddings_load_model_inputs(ctypes.Structure):
    _fields_ = [("threads", ctypes.c_int),
                ("model_filename", ctypes.c_char_p),
                ("executable_path", ctypes.c_char_p),
                ("kcpp_main_gpu", ctypes.c_int),
                ("gpulayers", ctypes.c_int),
                ("flash_attention", ctypes.c_bool),
                ("use_mmap", ctypes.c_bool),
                ("embeddingsmaxctx", ctypes.c_int),
                ("devices_override", ctypes.c_char_p),
                ("quiet", ctypes.c_bool),
                ("debugmode", ctypes.c_int)]

class embeddings_generation_inputs(ctypes.Structure):
    _fields_ = [("prompt", ctypes.c_char_p),
                ("truncate", ctypes.c_bool)]

class embeddings_generation_outputs(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int),
                ("count", ctypes.c_int),
                ("data", ctypes.c_char_p)]

class music_load_model_inputs(ctypes.Structure):
    _fields_ = [("musicllm_filename", ctypes.c_char_p),
                ("musicembedding_filename", ctypes.c_char_p),
                ("musicdiffusion_filename", ctypes.c_char_p),
                ("musicvae_filename", ctypes.c_char_p),
                ("lowvram", ctypes.c_bool),
                ("executable_path", ctypes.c_char_p),
                ("kcpp_main_gpu", ctypes.c_int),
                ("devices_override", ctypes.c_char_p),
                ("quiet", ctypes.c_bool),
                ("debugmode", ctypes.c_int)]

class music_generation_inputs(ctypes.Structure):
    _fields_ = [("is_planner_mode", ctypes.c_bool),
                ("stereo", ctypes.c_bool),
                ("use_mp3", ctypes.c_bool),
                ("gen_codes", ctypes.c_bool),
                ("rewrite_caption", ctypes.c_bool),
                ("input_json", ctypes.c_char_p),
                ("music_reference_audio_data", ctypes.c_char_p)]

class music_generation_outputs(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int),
                ("music_output_json", ctypes.c_char_p),
                ("data", ctypes.c_char_p)]

class StdoutRedirector:
    def __init__(self, writer):
        self.writer = writer
        self.terminal = sys.__stdout__
    def write(self, message):
        try:
            # Always write to terminal, then duplicate to pipe writer
            self.terminal.write(message)
            self.terminal.flush()
            if self.writer:
                try:
                    self.writer.write(message)
                    self.writer.flush()
                except Exception:
                    self.writer = None
        except Exception:
            pass
    def flush(self):
        self.terminal.flush()

class MCPStdioClient:
    def resolve_command(self, command, cwd=None):
        resolved = shutil.which(command)
        if resolved:
            return resolved
        if cwd and isinstance(command, str) and not os.path.isabs(command):
            if os.path.dirname(command):
                relative_cmd = os.path.abspath(os.path.join(cwd, command))
                if os.path.exists(relative_cmd):
                    return relative_cmd
            else:
                resolved = shutil.which(command, path=cwd)
                if resolved:
                    return resolved
        return command # fallback

    def __init__(self,command,largs,env=None,cwd=None):
        if isinstance(command, str):
            command = self.resolve_command(command, cwd)
            cmd = [command]
        else:
            cmd = list(command)
        if largs:
            cmd.extend(largs)
        full_env = os.environ.copy()
        if env:
            full_env.update(env)
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1,
            env=full_env,
            cwd=cwd
        )
        self.lock = threading.Lock()
        self.stderr_buffer = []
        self.stderr_limit = 20
        self.alive = True
        self.stderr_thread = threading.Thread(
            target=self._read_stderr,
            daemon=True
        )
        self.stderr_thread.start()

        self._pending = {}
        self._pending_lock = threading.Lock()
        self.stdout_thread = threading.Thread(
            target=self._read_stdout,
            daemon=True
        )
        self.stdout_thread.start()

    def _read_stderr(self):
        try:
            for line in self.process.stderr:
                if not line:
                    break
                line = line.rstrip()
                self.stderr_buffer.append(line)
                if len(self.stderr_buffer) > self.stderr_limit:
                    self.stderr_buffer.pop(0)
        finally:
            self.alive = False
    def _read_stdout(self):  # notifications (no id) are silently dropped
        try:
            for line in self.process.stdout:
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                msg_id = msg.get("id")
                if msg_id is not None:
                    with self._pending_lock:
                        q = self._pending.get(msg_id)
                    if q:
                        q.put(msg)
                    else:
                        print(f"[MCP] Unexpected response id: {msg_id}")
        finally:
            self.alive = False
            with self._pending_lock:
                for q in self._pending.values():
                    q.put(None)

    def send(self, message: dict, await_response=True) -> dict: # Send JSON-RPC request and wait for response.
        line = json.dumps(message)
        msg_id = message.get("id")

        if await_response and msg_id is None:
            raise ValueError("Cannot await response for a message without an 'id' field")

        response_q = queue.Queue()

        try:
            with self._pending_lock:
                if await_response and msg_id is not None:
                    self._pending[msg_id] = response_q
                with self.lock:
                    if self.process.stdin.closed:
                        raise RuntimeError("MCP server stdin is closed")
                    self.process.stdin.write(line + "\n")
                    self.process.stdin.flush()
        except Exception:
            if await_response and msg_id is not None:
                with self._pending_lock:
                    self._pending.pop(msg_id, None)
            raise

        if not await_response:
            return None
        try:
            response = response_q.get(timeout=180)
        except queue.Empty:
            raise RuntimeError("MCP server timed out (no response in 180s)")
        finally:
            with self._pending_lock:
                self._pending.pop(msg_id, None)
        if response is None:
            errmsg = "\n".join(self.stderr_buffer[-10:])
            print(f"[MCP Server Error!]\n{errmsg}")
            raise RuntimeError("MCP server closed stdout")
        return response
    def notify(self, message: dict) -> None: # Send JSON-RPC notification (no response expected).
        line = json.dumps(message)
        with self.lock:
            if self.process.stdin.closed:
                raise RuntimeError("MCP server stdin is closed")
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()
    def terminate(self):
        self.process.terminate()

class MCPHTTPClient:
    def __init__(self, url, headers=None, timeout=180.0):
        global nocertify
        self.url = url
        self.headers = {"Content-Type": "application/json","Accept": "application/json, text/event-stream"}
        if headers:
            self.headers.update(headers)
        self.timeout = timeout
        ssl_cert_dir = os.environ.get('SSL_CERT_DIR')
        if not ssl_cert_dir and not nocertify and os.name != 'nt':
            os.environ['SSL_CERT_DIR'] = '/etc/ssl/certs'

    def _read_sse(self, response) -> bytes:
        json_events = []
        buf = []
        for raw in response:
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            if not line: # end of SSE event
                if buf:
                    payload = "\n".join(buf)
                    if payload and payload[0] in "{[":
                        json_events.append(payload)
                    buf = []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                buf.append(line[5:].lstrip())
        if buf: # flush last event
            payload = "\n".join(buf)
            if payload and payload[0] in "{[":
                json_events.append(payload)
        if not json_events:
            raise RuntimeError("MCP HTTP server returned no JSON SSE response")
        return json_events[-1].encode("utf-8")


    def send(self, message: dict, await_response=True) -> dict: # Send JSON-RPC request and return response.
        data = json.dumps(message).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers=self.headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                sid = response.headers.get("MCP-Session-Id","92604d65-d82c-468a-96e9-cf4463ba68fc")
                if sid:
                    self.headers["MCP-Session-Id"] = sid
                ctype = response.headers.get("Content-Type","")
                body = self._read_sse(response) if "text/event-stream" in ctype else response.read()
        except urllib.error.HTTPError as e: # HTTP error with possible body
            error_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"MCP HTTP error {e.code}: {error_body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"MCP HTTP connection failed: {e.reason}") from e
        if not await_response:
            return None
        if not body:
            raise RuntimeError("MCP HTTP server returned empty response")
        try:
            return json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as e:
            raise RuntimeError(f"MCP HTTP server returned invalid JSON: {body!r}") from e

    def notify(self, message: dict) -> None: # Send JSON-RPC notification (no response expected).
        data = json.dumps(message).encode("utf-8")
        req = urllib.request.Request(self.url,data=data,headers=self.headers,method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout):
                pass
        except urllib.error.HTTPError as e: # Notifications may still return 204/empty; HTTPError means failure
            error_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"MCP HTTP notification failed ({e.code}): {error_body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"MCP HTTP notification connection failed: {e.reason}") from e


def getdirpath():
    return os.path.dirname(os.path.realpath(__file__))
def getabspath():
    # Installed launchers may be symlinks in PREFIX/bin.
    return getdirpath()
def file_exists(filename):
    return os.path.exists(os.path.join(getdirpath(), filename))

def get_kcpp_bin_path(filename):
    base_path = getattr(sys, '_MEIPASS', getabspath())
    bundled_path = os.path.join(base_path, filename)
    if os.path.exists(bundled_path):
        return bundled_path
    return os.path.join(base_path, "kcpp_src", "bin", filename)

def suppress_stdout():
    global saved_stdout, saved_stderr, saved_stdout_py, saved_stderr_py, stdout_nullfile, stdout_nullfile_py
    if not saved_stdout and not saved_stderr and not saved_stdout_py and not saved_stderr_py and not stdout_nullfile and not stdout_nullfile_py:
        sys.stdout.flush()
        sys.stderr.flush()
        saved_stdout = os.dup(sys.stdout.fileno())
        saved_stderr = os.dup(sys.stderr.fileno())
        saved_stderr_py = sys.stderr
        saved_stdout_py = sys.stdout
        stdout_nullfile = os.open(os.devnull, os.O_WRONLY)
        stdout_nullfile_py = open(os.devnull, 'w')
        os.dup2(stdout_nullfile, sys.stdout.fileno())
        os.dup2(stdout_nullfile, sys.stderr.fileno())
        sys.stderr = sys.stdout = stdout_nullfile_py

def restore_stdout():
    global saved_stdout, saved_stderr, saved_stdout_py, saved_stderr_py, stdout_nullfile, stdout_nullfile_py
    if saved_stdout and saved_stderr and saved_stdout_py and saved_stderr_py and stdout_nullfile and stdout_nullfile_py:
        sys.stdout = saved_stdout_py
        sys.stderr = saved_stderr_py
        os.dup2(saved_stdout, sys.stdout.fileno())
        os.dup2(saved_stderr, sys.stderr.fileno())
        os.close(stdout_nullfile)
        stdout_nullfile_py.close()
        os.close(saved_stdout)
        os.close(saved_stderr)
        saved_stdout = saved_stderr = saved_stdout_py = saved_stderr_py = stdout_nullfile = stdout_nullfile_py = None

def get_default_threads():
    physical_core_limit = 1
    if os.cpu_count() is not None and os.cpu_count()>1:
        physical_core_limit = os.cpu_count() // 2
    default_threads = (physical_core_limit if physical_core_limit<=3 else max(3,physical_core_limit-1))
    processor = platform.processor()
    if 'Intel' in processor:
        default_threads = (8 if default_threads > 8 else default_threads) #this helps avoid e-cores.
    if default_threads > 64:
        print(f"Auto CPU Threads capped at 64 (instead of {default_threads}). You can override this by passing an explicit number of --threads.")
        default_threads = 64
    return default_threads

def pick_existant_file(ntoption,nonntoption):
    precompiled_prefix = "precompiled_"
    ntexist = file_exists(ntoption)
    nonntexist = file_exists(nonntoption)
    precompiled_ntexist = file_exists(precompiled_prefix+ntoption)
    precompiled_nonntexist = file_exists(precompiled_prefix+nonntoption)
    if os.name == 'nt':
        if not ntexist and precompiled_ntexist:
            return (precompiled_prefix+ntoption)
        if nonntexist and not ntexist:
            return nonntoption
        return ntoption
    else:
        if not nonntexist and precompiled_nonntexist:
            return (precompiled_prefix+nonntoption)
        if ntexist and not nonntexist:
            return ntoption
        return nonntoption

lib_default = pick_existant_file("koboldcpp_default.dll","koboldcpp_default.so")
lib_failsafe = pick_existant_file("koboldcpp_failsafe.dll","koboldcpp_failsafe.so")
lib_noavx2 = pick_existant_file("koboldcpp_noavx2.dll","koboldcpp_noavx2.so")
lib_vulkan_failsafe = pick_existant_file("koboldcpp_vulkan_failsafe.dll","koboldcpp_vulkan_failsafe.so")
lib_cublas = pick_existant_file("koboldcpp_cublas.dll","koboldcpp_cublas.so")
lib_hipblas = pick_existant_file("koboldcpp_hipblas.dll","koboldcpp_hipblas.so")
lib_vulkan = pick_existant_file("koboldcpp_vulkan.dll","koboldcpp_vulkan.so")
lib_vulkan_noavx2 = pick_existant_file("koboldcpp_vulkan_noavx2.dll","koboldcpp_vulkan_noavx2.so")
lib_common = pick_existant_file("koboldcpp_common.dll","koboldcpp_common.so")
libname = ""
lib_option_pairs = [
    (lib_default, "Use CPU"),
    (lib_cublas, "Use CUDA"),
    (lib_hipblas, "Use hipBLAS (ROCm)"),
    (lib_vulkan, "Use Vulkan"),
    (lib_noavx2, "Use CPU (Old CPU)"),
    (lib_vulkan_noavx2, "Use Vulkan (Old CPU)"),
    (lib_vulkan_failsafe, "Use Vulkan (Older CPU)"),
    (lib_failsafe, "Failsafe Mode (Older CPU)")]
default_option, cublas_option, hipblas_option, vulkan_option, noavx2_option, vulkan_noavx2_option, vulkan_failsafe_option, failsafe_option = (opt if file_exists(lib) or (os.name == 'nt' and file_exists(opt + ".dll")) else None for lib, opt in lib_option_pairs)
runopts = [opt for lib, opt in lib_option_pairs if file_exists(lib)]

def init_library():
    global handle, args, libname, common_backend_handle, backend_variant_handle, dll_directory_handles
    global lib_default,lib_failsafe,lib_noavx2,lib_vulkan_failsafe,lib_cublas,lib_hipblas,lib_vulkan,lib_vulkan_noavx2

    libname = lib_default

    if not args: # debug helper: koboldcpp.py loaded by external script
        pass
    elif args.noavx2: #failsafe implies noavx2 always
        if args.failsafe and (args.usevulkan is not None) and file_exists(lib_vulkan_failsafe):
            libname = lib_vulkan_failsafe
        elif (args.usevulkan is not None) and file_exists(lib_vulkan_noavx2):
            libname = lib_vulkan_noavx2
        elif (args.failsafe) and file_exists(lib_failsafe):
            print("!!! Attempting to use FAILSAFE MODE !!!")
            libname = lib_failsafe
        elif file_exists(lib_noavx2):
            libname = lib_noavx2
    elif (args.usecuda is not None):
        if file_exists(lib_cublas):
            libname = lib_cublas
        elif file_exists(lib_hipblas):
            libname = lib_hipblas
    elif (args.usevulkan is not None):
        if file_exists(lib_vulkan):
            libname = lib_vulkan
        elif file_exists(lib_vulkan_noavx2):
            libname = lib_vulkan_noavx2
    elif libname == lib_default and not file_exists(lib_default) and file_exists(lib_noavx2):
        libname = lib_noavx2

    print("Initializing dynamic library: " + libname)
    dir_path = getdirpath()
    abs_path = getabspath()

    if os.name == 'posix' and "GGML_METAL_PATH_RESOURCES" not in os.environ:
        metal_resource_path = os.path.join(dir_path, "kernels")
        if os.path.isdir(metal_resource_path):
            os.environ["GGML_METAL_PATH_RESOURCES"] = dir_path

    #add all potential paths
    if os.name=='nt':
        dll_directory_handles.append(os.add_dll_directory(dir_path))
        dll_directory_handles.append(os.add_dll_directory(abs_path))
        dll_directory_handles.append(os.add_dll_directory(os.getcwd()))
        if libname == lib_cublas and "CUDA_PATH" in os.environ:
            newpath = os.path.join(os.environ["CUDA_PATH"], "bin")
            if os.path.exists(newpath):
                dll_directory_handles.append(os.add_dll_directory(newpath))
        if libname == lib_hipblas and "HIP_PATH" in os.environ:
            newpath = os.path.join(os.environ["HIP_PATH"], "bin")
            if os.path.exists(newpath):
                dll_directory_handles.append(os.add_dll_directory(newpath))

    # GNU/MinGW variants contain only the ISA/backend-specific runtime.  The
    # public API and all portable model code live in koboldcpp_common.  CUDA and
    # HIP remain monolithic for now, as do older/pre-commonized distributions.
    use_common_library = (
        file_exists(lib_common)
        and libname not in (lib_cublas, lib_hipblas)
    )

    if use_common_library:
        backend_path = os.path.join(dir_path, libname)
        common_path = os.path.join(dir_path, lib_common)
        if os.name == 'nt':
            # Each backend directory contains a tiny, fixed-name PE forwarder.
            # It routes common's imports to the selected, descriptively named
            # backend DLL without creating or renaming anything at runtime.
            backend_stem = os.path.splitext(os.path.basename(libname))[0]
            route_dir = os.path.join(dir_path, "backend_routes", backend_stem)
            route_path = os.path.join(route_dir, "koboldcpp_backend.dll")
            if not os.path.isfile(route_path):
                raise FileNotFoundError("Missing backend route DLL: " + route_path)
            dll_directory_handles.append(os.add_dll_directory(route_dir))
            # Load the actual backend by absolute path before its forwarder.
            # Windows 7 does not reliably apply AddDllDirectory search paths
            # while resolving a forwarded export's target DLL.
            backend_variant_handle = ctypes.CDLL(backend_path)
            common_backend_handle = ctypes.CDLL(route_path)
            handle = ctypes.CDLL(common_path)
        else:
            # Every variant has the common koboldcpp_backend.so SONAME. Loading
            # the selected file globally satisfies koboldcpp_common's dependency.
            common_backend_handle = ctypes.CDLL(backend_path, mode=ctypes.RTLD_GLOBAL)
            handle = ctypes.CDLL(common_path)
        print("Loaded shared common library: " + lib_common)
    else:
        handle = ctypes.CDLL(os.path.join(dir_path, libname))

    handle.load_model.argtypes = [load_model_inputs]
    handle.load_model.restype = ctypes.c_bool
    handle.generate.argtypes = [generation_inputs]
    handle.generate.restype = generation_outputs
    handle.new_token.restype = ctypes.c_char_p
    handle.new_token.argtypes = [ctypes.c_int]
    handle.get_stream_count.restype = ctypes.c_int
    handle.has_finished.restype = ctypes.c_bool
    handle.batch_generate_enabled.restype = ctypes.c_bool
    handle.batch_generate_submit.argtypes = [generation_inputs]
    handle.batch_generate_submit.restype = ctypes.c_int
    handle.batch_generate_has_finished.argtypes = [ctypes.c_int]
    handle.batch_generate_has_finished.restype = ctypes.c_bool
    handle.batch_generate_stream_count.argtypes = [ctypes.c_int]
    handle.batch_generate_stream_count.restype = ctypes.c_int
    handle.batch_generate_new_token.argtypes = [ctypes.c_int, ctypes.c_int]
    handle.batch_generate_new_token.restype = ctypes.c_char_p
    handle.batch_generate_pending_output.argtypes = [ctypes.c_int]
    handle.batch_generate_pending_output.restype = ctypes.c_char_p
    handle.batch_generate_result.argtypes = [ctypes.c_int]
    handle.batch_generate_result.restype = generation_outputs
    handle.batch_generate_abort.argtypes = [ctypes.c_int]
    handle.batch_generate_abort.restype = ctypes.c_bool
    handle.batch_generate_release.argtypes = [ctypes.c_int]
    handle.batch_generate_release.restype = None
    handle.has_audio_support.restype = ctypes.c_bool
    handle.has_vision_support.restype = ctypes.c_bool
    handle.get_last_eval_time.restype = ctypes.c_float
    handle.get_last_process_time.restype = ctypes.c_float
    handle.get_last_token_count.restype = ctypes.c_int
    handle.get_last_input_count.restype = ctypes.c_int
    handle.get_last_seed.restype = ctypes.c_int
    handle.get_last_draft_success.restype = ctypes.c_int
    handle.get_last_draft_failed.restype = ctypes.c_int
    handle.get_total_img_gens.restype = ctypes.c_int
    handle.get_total_tts_gens.restype = ctypes.c_int
    handle.get_total_transcribe_gens.restype = ctypes.c_int
    handle.get_total_gens.restype = ctypes.c_int
    handle.get_last_stop_reason.restype = ctypes.c_int
    handle.abort_generate.restype = ctypes.c_bool
    handle.token_count.restype = token_count_outputs
    handle.get_pending_output.restype = ctypes.c_char_p
    handle.get_chat_template.restype = ctypes.c_char_p
    handle.parse_chat_tool_calls.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_bool, ctypes.c_bool]
    handle.parse_chat_tool_calls.restype = ctypes.c_char_p

    handle.calc_new_state_kv.restype = ctypes.c_size_t
    handle.calc_new_state_tokencount.restype = ctypes.c_size_t
    handle.calc_old_state_kv.argtypes = [ctypes.c_int]
    handle.calc_old_state_kv.restype = ctypes.c_size_t
    handle.calc_old_state_tokencount.argtypes = [ctypes.c_int]
    handle.calc_old_state_tokencount.restype = ctypes.c_size_t
    handle.save_state_kv.argtypes = [ctypes.c_int]
    handle.save_state_kv.restype = ctypes.c_size_t
    handle.load_state_kv.argtypes = [ctypes.c_int]
    handle.load_state_kv.restype = ctypes.c_bool
    handle.clear_state_kv.restype = ctypes.c_bool
    handle.sd_load_model.argtypes = [sd_load_model_inputs]
    handle.sd_load_model.restype = ctypes.c_bool
    handle.sd_generate.argtypes = [sd_generation_inputs]
    handle.sd_generate.restype = sd_generation_outputs
    handle.sd_upscale.argtypes = [sd_upscale_inputs]
    handle.sd_upscale.restype = sd_generation_outputs
    handle.sd_get_info.argtypes = []
    handle.sd_get_info.restype = sd_info_outputs
    handle.sd_abort_generation.argtypes = []
    handle.sd_abort_generation.restype = None
    handle.sd_get_ongoing_generation_info.argtypes = []
    handle.sd_get_ongoing_generation_info.restype = sd_info_outputs
    handle.sd_request_ongoing_generation_preview.argtypes = []
    handle.sd_request_ongoing_generation_preview.restype = None
    handle.whisper_load_model.argtypes = [whisper_load_model_inputs]
    handle.whisper_load_model.restype = ctypes.c_bool
    handle.whisper_generate.argtypes = [whisper_generation_inputs]
    handle.whisper_generate.restype = whisper_generation_outputs
    handle.whisper_is_speech_model_loaded.argtypes = []
    handle.whisper_is_speech_model_loaded.restype = ctypes.c_bool
    handle.tts_load_model.argtypes = [tts_load_model_inputs]
    handle.tts_load_model.restype = ctypes.c_bool
    handle.tts_generate.argtypes = [tts_generation_inputs]
    handle.tts_generate.restype = tts_generation_outputs
    handle.tts_requires_reference_text.argtypes = [tts_generation_inputs]
    handle.tts_requires_reference_text.restype = ctypes.c_bool
    handle.embeddings_load_model.argtypes = [embeddings_load_model_inputs]
    handle.embeddings_load_model.restype = ctypes.c_bool
    handle.embeddings_generate.argtypes = [embeddings_generation_inputs]
    handle.embeddings_generate.restype = embeddings_generation_outputs
    handle.music_load_model.argtypes = [music_load_model_inputs]
    handle.music_load_model.restype = ctypes.c_bool
    handle.music_generate.argtypes = [music_generation_inputs]
    handle.music_generate.restype = music_generation_outputs
    handle.music_get_family.argtypes = []
    handle.music_get_family.restype = ctypes.c_char_p
    handle.last_logprobs.restype = last_logprobs_outputs
    handle.detokenize.argtypes = [detokenize_inputs]
    handle.detokenize.restype = ctypes.c_char_p
    handle.launch_rpc_server.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    handle.launch_rpc_server.restype = ctypes.c_bool
    handle.set_environment_variable.restype = ctypes.c_int
    handle.set_environment_variable.argtypes = [ctypes.c_char_p, ctypes.c_char_p]

def prepare_rpc_cache_dir(cache_dir):
    if not cache_dir:
        return ""
    cache_dir = os.path.abspath(cache_dir)
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError as e:
        print(f"Could not create RPC cache directory {cache_dir}: {e}. RPC cache disabled.")
        return ""
    print(f"RPC tensor cache directory: {cache_dir}")
    print("Warning: RPC tensor cache is enabled. Cached tensors are never deleted, so this\ndirectory grows by roughly the offloaded size of each new model clients load.\nAny client that connects can write to the cache and could poison it for other\nclients, so only enable it if you trust every client that can reach this server.")
    return cache_dir

def set_backend_props(inputs):
    # we must force an explicit tensor split
    # otherwise the default will divide equally and multigpu crap will slow it down badly
    inputs.kcpp_main_gpu = -1
    if(args.maingpu is not None and args.maingpu>=0):
        inputs.kcpp_main_gpu = args.maingpu

    if args.usecuda:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if not args.tensor_split:
        if (args.usecuda and "0" in args.usecuda):
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            os.environ["HIP_VISIBLE_DEVICES"] = "0"
            inputs.kcpp_main_gpu = 0
        elif (args.usecuda and "1" in args.usecuda):
            os.environ["CUDA_VISIBLE_DEVICES"] = "1"
            os.environ["HIP_VISIBLE_DEVICES"] = "1"
            inputs.kcpp_main_gpu = 0
        elif (args.usecuda and "2" in args.usecuda):
            os.environ["CUDA_VISIBLE_DEVICES"] = "2"
            os.environ["HIP_VISIBLE_DEVICES"] = "2"
            inputs.kcpp_main_gpu = 0
        elif (args.usecuda and "3" in args.usecuda):
            os.environ["CUDA_VISIBLE_DEVICES"] = "3"
            os.environ["HIP_VISIBLE_DEVICES"] = "3"
            inputs.kcpp_main_gpu = 0
    else:
        if(args.maingpu is None or args.maingpu<0):
            if (args.usecuda and "0" in args.usecuda):
                inputs.kcpp_main_gpu = 0
            elif (args.usecuda and "1" in args.usecuda):
                inputs.kcpp_main_gpu = 1
            elif (args.usecuda and "2" in args.usecuda):
                inputs.kcpp_main_gpu = 2
            elif (args.usecuda and "3" in args.usecuda):
                inputs.kcpp_main_gpu = 3

    if "GGML_VK_VISIBLE_DEVICES" not in os.environ:
        if args.usevulkan: # is an empty array if using vulkan without defined gpu
            vulkangpus = ','.join([str(g) for g in args.usevulkan])
            handle.set_environment_variable("GGML_VK_VISIBLE_DEVICES".encode("UTF-8"),vulkangpus.encode("UTF-8"))

    # Test high-priority Vulkan allocations on all supported devices. This is
    # consumed when the Vulkan device is initialized during model loading.
    if args.usevulkan is not None:
        handle.set_environment_variable(b"GGML_VK_ENABLE_MEMORY_PRIORITY", b"1")

    # Pass UI/CLI Flash Attention settings through the existing native setter.
    # Only the Vulkan backend consumes these values; applying them unconditionally
    # also covers explicit --device Vulkan0 launches that do not use --usevulkan.
    # Explicit 0 values override inherited shell flags, so users do not need to
    # manage GGML_VK_FA_* process environment variables themselves.
    fa_max_kv = tryparseint(getattr(args, "vkfamaxkvpersplit", 4096), 4096)
    fa_min_query_rows = tryparseint(getattr(args, "vkfaminqueryrows", 64), 64)
    if not 0 <= fa_max_kv <= 0xFFFFFFFF:
        raise ValueError("Vulkan FA max KV positions per split must be between 0 and 4294967295")
    if not 1 <= fa_min_query_rows <= 0xFFFFFFFF:
        raise ValueError("Vulkan FA minimum query rows must be between 1 and 4294967295")
    fa_submit_each_split = tryparseint(getattr(args, "vkfasubmiteachsplit", True), 1) != 0
    fa_diagnostics = tryparseint(getattr(args, "vkfadiagnostics", False), 0) != 0
    vk_fa_settings = {
        "GGML_VK_FA_MAX_KV_PER_SPLIT": str(fa_max_kv),
        "GGML_VK_FA_SUBMIT_EACH_SPLIT_MIN_QUERY_ROWS": str(fa_min_query_rows),
        "GGML_VK_FA_SUBMIT_EACH_SPLIT": "1" if fa_submit_each_split else "0",
        "GGML_VK_FA_DIAGNOSTICS": "1" if fa_diagnostics else "0",
    }
    for setting_name, setting_value in vk_fa_settings.items():
        status = handle.set_environment_variable(setting_name.encode("UTF-8"), setting_value.encode("UTF-8"))
        if status != 0:
            raise RuntimeError(f"Could not apply Vulkan Flash Attention setting {setting_name} (status={status})")

    # set universal flags
    inputs.devices_override = (args.device if args.device else "").encode("UTF-8")
    inputs.quiet = args.quiet
    inputs.debugmode = args.debugmode
    inputs.executable_path = (getdirpath()+"/").encode("UTF-8")

    return inputs

def end_trim_to_sentence(input_text):
    enders = ['.', '!', '?', '*', '"', ')', '}', '`', ']', ';', '…']
    last = -1
    for ender in enders:
        last = max(last, input_text.rfind(ender))
    nl = input_text.rfind("\n")
    last = max(last, nl)
    if last > 0:
        return input_text[:last + 1].strip()
    return input_text.strip()

def tryparseint(value,fallback):
    if value is None:
        return fallback
    if isinstance(value, str):
        lower_value = value.lower()
        if lower_value == "true":
            return 1
        if lower_value == "false":
            return 0
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
def tryparsefloat(value,fallback):
    if value is None:
        return fallback
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else fallback
    except (TypeError, ValueError, OverflowError):
        return fallback

def write_json_atomic(path, obj): #write atomically when possible, with an in-place fallback for compatibility
    path = os.path.realpath(path) #replace the real file, not a symlink pointing at it
    tmp = path + ".tmp"
    atomic_error = None
    try:
        f = open(tmp, 'w', encoding='utf-8')
    except OSError as e: #cannot create a file next to the target, e.g. a read-only directory
        f = None
        atomic_error = e
    if f:
        try:
            with f:
                json.dump(obj, f)
                f.flush()
                os.fsync(f.fileno())
            try:
                shutil.copymode(path, tmp)
            except OSError:
                pass
            for attempt in range(5):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError as e: #windows: the target can be briefly held open by antivirus or sync tools
                    atomic_error = e
                    if attempt < 4:
                        time.sleep(0.1)
                except OSError as e: #the target cannot be replaced, e.g. a bind-mounted single file
                    atomic_error = e
                    break
        finally:
            try:
                os.remove(tmp)
            except OSError: #already swapped in, or locked by another program on windows. the windows case is untested, we have no windows machine
                pass
    print(f"Could not swap in '{path}' atomically ({atomic_error}), writing it in place instead.")
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f)

def replace_last_in_string(text: str, match: str, replacement: str) -> str:
    if match == "":
        return text
    head, sep, tail = text.rpartition(match)
    if sep == "":
        return text  # old not found
    return head + replacement + tail

def is_incomplete_utf8_sequence(byte_seq): #note, this will only flag INCOMPLETE sequences, corrupted ones will be ignored.
    try:
        byte_seq.decode('utf-8')
        return False  # Valid UTF-8
    except UnicodeDecodeError as e:
        if e.reason == 'unexpected end of data':
            return True #incomplete sequence
        return False #invalid sequence, but not incomplete

def strip_base64_prefix(encoded_data):
    if not encoded_data:
        return ""
    if encoded_data.startswith("data:image") or encoded_data.startswith("data:audio"):
        encoded_data = encoded_data.split(',', 1)[-1]
    return encoded_data

def get_audio_response_format(genparams, audio_data):
    if audio_data.startswith(b"ID3") or audio_data[:2] == b"\xff\xfb" or audio_data[:2] == b"\xff\xf3" or audio_data[:2] == b"\xff\xf2":
        return "mp3", "audio/mpeg"
    if audio_data.startswith(b"RIFF") and audio_data[8:12] == b"WAVE":
        return "wav", "audio/wav"
    use_mp3 = genparams.get("use_mp3", False)
    if isinstance(use_mp3, str):
        use_mp3 = use_mp3.lower() in ("1", "true", "yes", "on")
    if genparams.get("response_format") == "mp3" or use_mp3:
        return "mp3", "audio/mpeg"
    return "wav", "audio/wav"

def fix_unquoted_keys(s: str) -> str:
    """
    Fix JSON with unquoted keys by only quoting identifiers that appear
    in key position (after '{' or ',' at object level, before ':').
    Uses a state machine to track position in the JSON structure.
    Returns the original input if malformed nesting prevents progress.
    """
    result = []
    i = 0
    n = len(s)
    def skip_whitespace():
        nonlocal i
        while i < n and s[i].isspace():
            result.append(s[i])
            i += 1
    def read_string():
        """Read a quoted string, handling escape sequences correctly."""
        nonlocal i
        assert s[i] == '"'
        result.append(s[i])
        i += 1
        while i < n:
            ch = s[i]
            result.append(ch)
            i += 1
            if ch == '\\':
                if i < n:
                    result.append(s[i])
                    i += 1
            elif ch == '"':
                break
    def read_value():
        """Read any JSON value."""
        nonlocal i
        skip_whitespace()
        if i >= n:
            return
        ch = s[i]
        if ch == '{':
            read_object()
        elif ch == '[':
            read_array()
        elif ch == '"':
            read_string()
        else:
            while i < n and s[i] not in ',}]':
                result.append(s[i])
                i += 1
    def read_object():
        nonlocal i
        result.append(s[i])
        i += 1
        skip_whitespace()
        if i < n and s[i] == '}':
            result.append(s[i])
            i += 1
            return
        while i < n:
            start = i
            skip_whitespace()
            if i < n and s[i] == '"':
                read_string()
            elif i < n and re.match(r'[a-zA-Z_]', s[i]):
                key = []
                while i < n and re.match(r'[a-zA-Z0-9_]', s[i]):
                    key.append(s[i])
                    i += 1
                result.append('"' + ''.join(key) + '"')
            skip_whitespace()
            if i < n and s[i] == ':':
                result.append(s[i])
                i += 1
            read_value()
            skip_whitespace()
            if i >= n or s[i] == '}':
                break
            if s[i] == ',':
                result.append(s[i])
                i += 1
            if i == start:
                raise ValueError("Cannot advance while repairing JSON object")
        if i < n and s[i] == '}':
            result.append(s[i])
            i += 1
    def read_array():
        nonlocal i
        result.append(s[i])
        i += 1
        skip_whitespace()
        if i < n and s[i] == ']':
            result.append(s[i])
            i += 1
            return
        while i < n:
            start = i
            read_value()
            skip_whitespace()
            if i >= n or s[i] == ']':
                break
            if s[i] == ',':
                result.append(s[i])
                i += 1
            if i == start:
                raise ValueError("Cannot advance while repairing JSON array")
        if i < n and s[i] == ']':
            result.append(s[i])
            i += 1
    try:
        read_value()
    except (ValueError, RecursionError):
        # Preserve the malformed input for the caller's JSON validation. Do not
        # return a partially repaired prefix that could look like a valid call.
        return s
    return ''.join(result)

def old_cpu_check(): #return -1 for pass, 0 if has avx2, 1 if has avx, 2 if has nothing
    shouldcheck = ((sys.platform == "linux" and platform.machine().lower() in ("x86_64", "amd64")) or
                  (os.name == 'nt' and platform.machine().lower() in ("amd64", "x86_64")))
    if not shouldcheck:
        return -1 #doesnt deal with avx at all.
    try:
        retflags = 0
        if sys.platform == "linux":
            with open('/proc/cpuinfo', 'r') as f:
                cpuinfo = f.read()
                cpuinfo = cpuinfo.lower()
                if 'avx' not in cpuinfo and 'avx2' not in cpuinfo:
                    retflags = 2
                elif 'avx2' not in cpuinfo:
                    retflags = 1
        elif os.name == 'nt':
            output = ""
            data = None
            output = subprocess.run([get_kcpp_bin_path("simplecpuinfo.exe")], capture_output=True, text=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS, encoding='utf-8', timeout=6).stdout
            data = json.loads(output)
            if data["avx2"]==0 and data["avx"]==0:
                retflags = 2
            elif data["avx2"]==0:
                retflags = 1
        return retflags
    except Exception:
        return -1 #cannot determine

def has_valid_model():
    return args.model_param or args.sdmodel or args.transcribemodel or args.ttsmodel or args.embeddingsmodel or args.musicdiffusion or args.musicllm or args.mcpfile or args.nomodel or args.rpcmode=="host"

def unpack_to_dir(destpath = ""):
    srcpath = getdirpath()
    cliunpack = False if destpath == "" else True
    print("Attempt to unpack KoboldCpp into directory...")

    if not cliunpack:
        from tkinter import messagebox
        destpath = zentk_askdirectory(title='Select an empty folder to unpack KoboldCpp')
        if not destpath:
            return

    if not os.path.isdir(destpath):
        os.makedirs(destpath)

    if os.path.isdir(srcpath) and os.path.isdir(destpath) and not os.listdir(destpath):
        try:
            if cliunpack:
                print(f"KoboldCpp will be extracted to {destpath}\nThis process may take several seconds to complete.")
            else:
                messagebox.showinfo("Unpack Starting", f"KoboldCpp will be extracted to {destpath}\nThis process may take several seconds to complete.")
            pyds_dir = os.path.join(destpath, 'pyds')
            using_pyinstaller_6 = False
            try:
                import pkg_resources
                piver = pkg_resources.get_distribution("pyinstaller").version
                print(f"PyInstaller Version: {piver}")
                if piver.startswith("6."):
                    using_pyinstaller_6 = True
                    os.makedirs(os.path.join(destpath, "_internal"), exist_ok=True)
                    pyds_dir = os.path.join(os.path.join(destpath, "_internal"), 'pyds')
            except Exception:
                pass
            os.makedirs(pyds_dir, exist_ok=True)
            for item in os.listdir(srcpath):
                s = os.path.join(srcpath, item)
                d = os.path.join(destpath, item)
                d2 = d  #this will be modified for pyinstaller 6 and unmodified for pyinstaller 5
                if using_pyinstaller_6:
                    d2 = os.path.join(os.path.join(destpath, "_internal"), item)
                if using_pyinstaller_6 and item.startswith('koboldcpp-launcher'):  # Move koboldcpp-launcher to its intended location
                    shutil.copy2(s, d)
                    continue
                if item.endswith('.pyd'):  # relocate pyds files to subdirectory
                    pyd = os.path.join(pyds_dir, item)
                    shutil.copy2(s, pyd)
                    continue
                if os.path.isdir(s):
                    shutil.copytree(s, d2, False, None)
                else:
                    shutil.copy2(s, d2)
            if cliunpack:
                print(f"KoboldCpp successfully extracted to {destpath}")
            else:
                messagebox.showinfo("KoboldCpp Unpack Success", f"KoboldCpp successfully extracted to {destpath}")
        except Exception as e:
            if cliunpack:
                print(f"An error occurred while unpacking: {e}")
            else:
                messagebox.showerror("Error", f"An error occurred while unpacking: {e}")
    else:
        if cliunpack:
            print("The target folder is not empty or invalid. Please select an empty folder.")
        else:
            messagebox.showwarning("Invalid Selection", "The target folder is not empty or invalid. Please select an empty folder.")

def exit_with_error(code, message, title="Error"):
    global using_gui_launcher
    print("")
    time.sleep(1)
    if using_gui_launcher:
        show_gui_msgbox(title, message)
    else:
        print(message, flush=True)
    time.sleep(2)
    sys.exit(code)

def utfprint(str, importance = 2): #0 = only debugmode, 1 = except quiet, 2 = always print
    if args.quiet and importance<2: #quiet overrides debugmode
        return
    if args.debugmode < 1:
        if importance==1 and (args.debugmode == -1 or args.quiet):
            return
        if importance==0:
            return
    maxlen = 40000
    if args.debugmode >= 1:
        maxlen = 240000
    try:
        strlength = len(str)
        if strlength > maxlen: #limit max output len
            str = str[:maxlen] + f"... (+{strlength-maxlen} chars)"
    except Exception:
        pass

    try:
        print(str)
    except UnicodeEncodeError:
        # Replace or omit the problematic character
        utf_string = str.encode('ascii', 'ignore').decode('ascii',"ignore")
        utf_string = utf_string.replace('\a', '') #remove bell characters
        print(utf_string)

def bring_terminal_to_foreground():
    if os.name=='nt':
        ctypes.windll.user32.ShowWindow(ctypes.windll.kernel32.GetConsoleWindow(), 9)
        ctypes.windll.user32.SetForegroundWindow(ctypes.windll.kernel32.GetConsoleWindow())

def simple_lcg_hash(input_string): #turns any string into a number between 10000 and 99999
    a = 1664525
    c = 1013904223
    m = 89999  # Modulo
    hash_value = 25343
    for char in input_string:
        hash_value = (a * hash_value + ord(char) + c) % m
    hash_value += 10000
    return hash_value

def string_has_overlap(str_a, str_b, maxcheck):
    max_overlap = min(maxcheck, len(str_a), len(str_b))
    for i in range(1, max_overlap + 1):
        if str_a[-i:] == str_b[:i]:
            return True
    return False

def string_contains_or_overlaps_sequence_substring(inputstr, sequences):
    if inputstr=="":
        return False
    for s in sequences:
        if s.strip()=="":
            continue
        if s.strip() in inputstr.strip() or inputstr.strip() in s.strip():
            return True
        if string_has_overlap(inputstr, s, 10):
            return True
    return False

def truncate_long_json(data, max_length):
    def truncate_middle(s, max_length):
        if len(s) <= max_length or max_length < 5:
            return s
        half = (max_length - 3) // 2
        return s[:half] + "..." + s[-half:]

    if isinstance(data, dict):
        new_data = {}
        for key, value in data.items():
            if isinstance(value, str):
                new_data[key] = truncate_middle(value, max_length)
            else:
                new_data[key] = truncate_long_json(value, max_length)
        return new_data
    elif isinstance(data, list):
        return [truncate_long_json(item, max_length) for item in data]
    elif isinstance(data, str):
        return truncate_middle(data, max_length)
    else:
        return data

def convert_json_to_gbnf(json_obj):
    try:
        try:
            from json_to_gbnf import SchemaConverter
        except ModuleNotFoundError:
            from kcpp_src.json_to_gbnf import SchemaConverter
        prop_order = []
        converter = SchemaConverter(
        prop_order={name: idx for idx, name in enumerate(prop_order)},
        allow_fetch=False,
        dotall=False,
        raw_pattern=False)
        schema = json.loads(json.dumps(json_obj))
        schema = converter.resolve_refs(schema, '')
        converter.visit(schema, '')
        outstr = converter.format_grammar()
        return outstr
    except Exception as e:
        print(f"JSON to GBNF failed: {e}")
        return ""

def get_capabilities():
    global savedata_obj, has_multiplayer, KcppVersion, friendlymodelname, friendlysdmodelname, fullsdmodelpath, password, fullwhispermodelpath, ttsmodelpath, embeddingsmodelpath, musicdiffusionmodelpath, musicllmmodelpath, has_audio_support, has_vision_support, mcp_connections
    global autoswapmode, textName, sttName, ttsName, embedName, musicName, imageName, mmprojName
    has_llm = not (friendlymodelname=="inactive") or (autoswapmode and textName is not None)
    has_txt2img = not (friendlysdmodelname=="inactive" or fullsdmodelpath=="") or (autoswapmode and imageName is not None)
    has_password = (password!="")
    has_whisper = (fullwhispermodelpath!="") or (autoswapmode and sttName is not None)
    has_search = True if args.websearch else False
    has_tts = (ttsmodelpath!="") or (autoswapmode and ttsName is not None)
    has_embeddings = (embeddingsmodelpath!="") or (autoswapmode and embedName is not None)
    has_music = (musicdiffusionmodelpath!="" or musicllmmodelpath!="") or (autoswapmode and musicName is not None)
    visionSupport = (has_vision_support) or (autoswapmode and mmprojName is not None) #todo: not always correct
    audioSupport = (has_audio_support) #todo: not always correct
    has_guidance = True if args.enableguidance else False
    has_jinja = True if args.jinja else False
    has_mcp = bool(args.websearch or (args.mcpfile and mcp_connections))
    admin_type = (2 if args.admin and args.admindir and args.adminpassword else (1 if args.admin and args.admindir else 0))
    has_router = True if args.routermode else False
    musicfamily_raw = handle.music_get_family()
    musicfamily = musicfamily_raw.decode("UTF-8", "ignore") if musicfamily_raw else "none"
    return {"result":"KoboldCpp", "version":KcppVersion, "protected":has_password, "llm":has_llm, "txt2img":has_txt2img,"vision":visionSupport,"audio":audioSupport,"transcribe":has_whisper,"multiplayer":has_multiplayer,"websearch":has_search,"tts":has_tts, "embeddings":has_embeddings, "music":has_music, "musicllm":bool(musicllmmodelpath), "musicfamily":musicfamily, "savedata":(savedata_obj is not None), "admin": admin_type, "router":has_router, "guidance": has_guidance, "jinja": has_jinja, "mcp":has_mcp, "parallelrequests":args.parallelrequests, "defaults_modified":bool(args.gendefaults)}


def scan_directory(dirpath, valid_exts, depth):
    files = []
    for entry in sorted(os.listdir(dirpath)): # Scan top-level directory
        full_path = os.path.join(dirpath, entry)
        if os.path.isfile(full_path) and entry.lower().endswith(valid_exts): # If toplevel file
            files.append(entry)
        elif depth > 0 and os.path.isdir(full_path): #if dir, scan up to 1 level deep
            for subentry in sorted(os.listdir(full_path)):
                sub_full_path = os.path.join(full_path, subentry)
                if os.path.isfile(sub_full_path) and subentry.lower().endswith(valid_exts):
                    rel_path = os.path.join(entry, subentry)
                    files.append(rel_path)
    return files


def get_current_admindir_list():
    opts = []
    if args.admin and args.admindir:
        dirpath = os.path.abspath(args.admindir)
        valid_exts = (".kcpps", ".kcppt", ".gguf")
        opts = scan_directory(dirpath, valid_exts, 1)
        opts.append("initial_model")
        opts.append("unload_model")
    return opts


def get_initial_admin_model(config_path, admin_dir):
    if not config_path or not admin_dir or not os.path.isdir(admin_dir):
        return "initial_model"
    dirpath = os.path.abspath(admin_dir)
    config_path = os.path.normcase(os.path.abspath(config_path))
    for name in scan_directory(dirpath, (".kcpps", ".kcppt"), 1):
        if os.path.normcase(os.path.abspath(os.path.join(dirpath, name))) == config_path:
            return name
    return "initial_model"


def dump_gguf_metadata(file_path): #if you're gonna copy this into your own project at least credit concedo
    chunk_size = 1024*1024*20  # read first 20mb of file
    try:
        data = None
        fptr = 0
        dt_table = ["u8","i8","u16","i16","u32","i32","f32","bool","str","arr","u64","i64","f64"] #13 types, else error
        tt_table = ["f32","f16","q4_0","q4_1","q4_2","q4_3","q5_0","q5_1","q8_0","q8_1","q2_k","q3_k","q4_k","q5_k","q6_k","q8_k","iq2_xxs","iq2_xs","iq3_xxs","iq1_s","iq4_nl","iq3_s","iq2_s","iq4_xs","i8","i16","i32","i64","f64","iq1_m","bf16","q4_0_4_4","q4_0_4_8","q4_0_8_8","tq1_0","tq2_0","iq4_nl_4_4","iq4_nl_4_8","iq4_nl_8_8","mxfp4","nvfp4","q1_0","unknown","unknown","unknown","unknown"]
        def read_data(datatype):
            nonlocal fptr, data, dt_table
            if datatype=="u32":
                val_bytes = data[fptr:fptr + 4]
                val = struct.unpack('<I', val_bytes)[0]
                fptr += 4
                return val
            if datatype=="u64":
                val_bytes = data[fptr:fptr + 8]
                val = struct.unpack('<Q', val_bytes)[0]
                fptr += 8
                return val
            if datatype=="i32":
                val_bytes = data[fptr:fptr + 4]
                val = struct.unpack('<i', val_bytes)[0]
                fptr += 4
                return val
            if datatype=="bool":
                val_bytes = data[fptr:fptr + 1]
                val = struct.unpack('<B', val_bytes)[0]
                fptr += 1
                return val
            if datatype=="f32":
                val_bytes = data[fptr:fptr + 4]
                val = struct.unpack('<f', val_bytes)[0]
                fptr += 4
                return val
            if datatype=="str":
                val_bytes = data[fptr:fptr + 8]
                str_len = struct.unpack('<Q', val_bytes)[0]
                fptr += 8
                val_bytes = data[fptr:fptr + str_len]
                str_val = val_bytes.split(b'\0', 1)[0].decode('utf-8')
                fptr += str_len
                return str_val
            if datatype == "u16":
                val_bytes = data[fptr:fptr + 2]
                val = struct.unpack('<H', val_bytes)[0]
                fptr += 2
                return val
            if datatype == "i16":
                val_bytes = data[fptr:fptr + 2]
                val = struct.unpack('<h', val_bytes)[0]
                fptr += 2
                return val
            if datatype == "u8":
                val_bytes = data[fptr:fptr + 1]
                val = struct.unpack('<B', val_bytes)[0]
                fptr += 1
                return val
            if datatype == "i8":
                val_bytes = data[fptr:fptr + 1]
                val = struct.unpack('<b', val_bytes)[0]
                fptr += 1
                return val
            if datatype=="arr":
                val_bytes = data[fptr:fptr + 4]
                arr_type = struct.unpack('<I', val_bytes)[0]
                fptr += 4
                val_bytes = data[fptr:fptr + 8]
                arr_elems = struct.unpack('<Q', val_bytes)[0]
                fptr += 8
                arr_vals = []
                for i in range(arr_elems):
                    dt_translated = dt_table[arr_type]
                    arr_val = read_data(dt_translated)
                    arr_vals.append(arr_val)
                return arr_vals
            print(f"Unknown Datatype: {datatype}")
            return

        fsize = os.path.getsize(file_path)
        if fsize < 512: #ignore files under file size limit
            print("This GGUF file is too small to analyze. Please ensure it is valid.")
            return
        with open(file_path, 'rb') as f:
            file_header = f.read(4)
            if file_header != b'GGUF': #file is not GGUF
                print(f"File does not seem to be a GGUF: {file_header}")
                return
            data = f.read(chunk_size)
            read_ver = read_data("u32")
            if read_ver < 2:
                print(f"This GGUF file is too old. Version detected: {read_ver}")
                return
            read_tensorcount = read_data("u64")
            read_kvcount = read_data("u64")
            print(f"*** GGUF FILE METADATA ***\nGGUF.version = {read_ver}\nGGUF.tensor_count = {read_tensorcount}\nGGUF.kv_count = {read_kvcount}")
            for kn in range(read_kvcount):
                curr_key = read_data("str")
                curr_datatype = read_data("u32")
                dt_translated = dt_table[curr_datatype]
                curr_val = read_data(dt_translated)
                if dt_translated=="arr":
                    print(f"{dt_translated}: {curr_key} = [{len(curr_val)}]")
                elif dt_translated=="str":
                    print(f"{dt_translated}: {curr_key} = {curr_val[:256]}")
                else:
                    print(f"{dt_translated}: {curr_key} = {curr_val}")
            print("\n*** GGUF TENSOR INFO ***")
            for kn in range(read_tensorcount):
                tensor_name = read_data("str")
                dims = read_data("u32")
                dim_val_str = "["
                for d in range(dims):
                    dim_val = read_data("u64")
                    dim_val_str += f"{'' if d==0 else ', '}{dim_val}"
                dim_val_str += "]"
                tensor_type = read_data("u32")
                read_data("u64") # tensor_offset not used
                tensor_type_str = tt_table[tensor_type]
                print(f"{kn:<3}: {tensor_type_str:<8} | {tensor_name:<30} | {dim_val_str}")
            print(f"Metadata and TensorInfo Bytes: {fptr}")
    except Exception as e:
        print(f"Error Analyzing File: {e}")
        return

def dump_safetensors_metadata(file_path):
    with open(file_path, 'rb') as f:
        size_bytes = f.read(8)
        if len(size_bytes) != 8:
            raise ValueError("Safetensors file is too small to contain a header.")
        header_size = struct.unpack('<Q', size_bytes)[0]
        # Bound the allocation before reading the JSON header. Tensor data is never read.
        if header_size > 100_000_000:
            raise ValueError("Safetensors header exceeds the 100 MB limit.")
        if header_size < 2 or header_size > os.fstat(f.fileno()).st_size - 8:
            raise ValueError("Invalid safetensors header length.")
        header_bytes = f.read(header_size)
        if len(header_bytes) != header_size:
            raise ValueError("Truncated safetensors header.")
        if not header_bytes.startswith(b'{'):
            raise ValueError("Safetensors header must start with a JSON object.")
        header = json.loads(header_bytes.decode('utf-8'))

    metadata = header.pop('__metadata__', {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError("Invalid safetensors metadata: expected string values.")
    for name, tensor in header.items():
        if not isinstance(tensor, dict) or not isinstance(tensor.get('dtype'), str):
            raise ValueError(f"Invalid safetensors tensor descriptor: {name}")
        shape = tensor.get('shape')
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid safetensors tensor shape: {name}")

    print(f"*** SAFETENSORS FILE METADATA ***\nSafetensors.tensor_count = {len(header)}\nSafetensors.kv_count = {len(metadata)}")
    for key, value in metadata.items():
        print(f"str: {key} = {value}")
    print("\n*** SAFETENSORS TENSOR INFO ***")
    for kn, (name, tensor) in enumerate(header.items()):
        print(f"{kn:<3}: {tensor['dtype']:<8} | {name:<30} | {tensor['shape']}")
    print(f"Metadata and TensorInfo Bytes: {8 + header_size}")

def read_gguf_metadata(file_path):
    chunk_size = 16384  # read only first 16kb of file
    try:
        def read_gguf_key(keyname,data,maxval):
            keylen = len(keyname)
            index = data.find(keyname)  # Search for the magic number, Read 2 chunks of 4 byte numbers
            if index != -1 and index + keylen + 8 <= chunk_size:
                start_index = index + keylen
                first_value_bytes = data[start_index:start_index + 4]
                second_value_bytes = data[start_index + 4:start_index + 8]
                # Unpack each 4 bytes as an unsigned int32 in little-endian format
                value1 = struct.unpack('<I', first_value_bytes)[0] #4 means its a uint32
                value2 = struct.unpack('<I', second_value_bytes)[0]
                if value1 == 4 and value2 > 0 and value2 <= maxval:
                    return value2 #contains the desired value
                return 0
            else:
                return 0 #not found

        fsize = os.path.getsize(file_path)
        if fsize < (chunk_size+256): #ignore files under 16kb
            return None
        with open(file_path, 'rb') as f:
            file_header = f.read(4)
            if file_header != b'GGUF': #file is not GGUF
                return None
            data = f.read(chunk_size)
            layercount = read_gguf_key(b'.block_count',data,512)
            head_count_kv = read_gguf_key(b'.attention.head_count_kv',data,8192)
            key_length = read_gguf_key(b'.attention.key_length',data,8192)
            val_length = read_gguf_key(b'.attention.value_length',data,8192)
            return [layercount,head_count_kv, max(key_length,val_length)]
    except Exception:
        return None

def extract_modelfile_params(filepath,sdfilepath,whisperfilepath,alignerfilepath,mmprojfilepath,draftmodelpath,ttsmodelpath,embdmodelpath,musicllmpath,musicditpath,musicvaepath):
    global modelfile_extracted_meta
    modelfile_extracted_meta = None
    sdfsize = 0
    whisperfsize = 0
    mmprojsize = 0
    draftmodelsize = 0
    ttsmodelsize = 0
    embdmodelsize = 0
    musicllmsize = 0
    musicditsize = 0
    musicvaesize = 0
    if sdfilepath and os.path.exists(sdfilepath):
        sdfsize = os.path.getsize(sdfilepath)
    if whisperfilepath and os.path.exists(whisperfilepath):
        whisperfsize = os.path.getsize(whisperfilepath)
    if alignerfilepath and os.path.exists(alignerfilepath):
        whisperfsize += os.path.getsize(alignerfilepath)
    if mmprojfilepath and os.path.exists(mmprojfilepath):
        mmprojsize = os.path.getsize(mmprojfilepath)
    if draftmodelpath and os.path.exists(draftmodelpath):
        draftmodelsize = os.path.getsize(draftmodelpath)
    if ttsmodelpath and os.path.exists(ttsmodelpath):
        ttsmodelsize = os.path.getsize(ttsmodelpath)
    if embdmodelpath and os.path.exists(embdmodelpath):
        embdmodelsize = os.path.getsize(embdmodelpath)
    if musicllmpath and os.path.exists(musicllmpath):
        musicllmsize = os.path.getsize(musicllmpath)
    if musicditpath and os.path.exists(musicditpath):
        musicditsize = os.path.getsize(musicditpath)
    if musicvaepath and os.path.exists(musicvaepath):
        musicvaesize = os.path.getsize(musicvaepath)
    if filepath and os.path.exists(filepath):
        try:
            fsize = os.path.getsize(filepath)
            if fsize>10000000: #dont bother with models < 10mb as they are probably bad
                ggufmeta = read_gguf_metadata(filepath)
                modelfile_extracted_meta = [filepath,ggufmeta,fsize,sdfsize,whisperfsize,mmprojsize,draftmodelsize,ttsmodelsize,embdmodelsize,musicllmsize,musicditsize,musicvaesize] #extract done. note that meta may be null
        except Exception:
            modelfile_extracted_meta = None

def autoset_gpu_layers(ctxsize, sdquanted, bbs, musiclowvram): #shitty algo to determine how many layers to use
    global showusedmemwarning, showmultigpuwarning, modelfile_extracted_meta, calulated_gpu_overhead # reference cached values instead
    gpumem = MaxMemory[0]
    usedmem = 0
    if MaxFreeMemory[0]>0:
        usedmem = MaxMemory[0]-MaxFreeMemory[0]
        if showusedmemwarning and usedmem > (2.5*1024*1024*1024):
            showusedmemwarning = False
            print(f"Note: KoboldCpp has detected that a significant amount of GPU VRAM ({usedmem/1024/1024} MB) is currently used by another application.\nFor best results, you may wish to close that application and then restart KoboldCpp.\n***")
    reservedmem = max(1.25*1024*1024*1024,(0.5*1024*1024*1024 + usedmem)) # determine vram overhead
    try:
        if not modelfile_extracted_meta:
            return 0
        layerlimit = 0
        fsize = modelfile_extracted_meta[2]
        fname = modelfile_extracted_meta[0]
        if fsize > (10*1024*1024): #dont bother with models < 10mb
            cs = ctxsize
            mem = gpumem
            if "-00001-of-00" in fname:
                match = re.search(r'-(\d{5})-of-(\d{5})\.', fname)
                if match:
                    total_parts = int(match.group(2))
                    if total_parts > 1 and total_parts <= 999:
                        if showmultigpuwarning:
                            showmultigpuwarning = False
                            print("Multi-Part GGUF detected. Layer estimates may not be very accurate - recommend setting layers manually.")
                        fsize *= total_parts

            calulated_gpu_overhead = 0
            unsubmitted_overhead = 0 #this overhead is used to calculate for local estimate but not sent to backend
            musicoh1 = 0
            musicoh2 = 0
            musicoh3 = 0
            if modelfile_extracted_meta[3] > 1024*1024*1024*5: #sdxl tax
                calulated_gpu_overhead += 1024*1024*1024*(9 - sdquanted * 1.5) # 9, 7.5, 6
            elif modelfile_extracted_meta[3] > 1024*1024*512: #normal sd tax
                calulated_gpu_overhead += 1024*1024*1024*(4.25 - sdquanted * 0.5) # 4.25, 3.75, 3.25
            if modelfile_extracted_meta[4] > 1024*1024*10: #whisper tax
                calulated_gpu_overhead += max(350*1024*1024,modelfile_extracted_meta[4]*1.5)
            if modelfile_extracted_meta[5] > 1024*1024*10: #mmproj tax (now internal to kcpp)
                unsubmitted_overhead += max(350*1024*1024,modelfile_extracted_meta[5]*1.5)
            if modelfile_extracted_meta[6] > 1024*1024*10: #draft model tax (now internal to kcpp)
                unsubmitted_overhead += (modelfile_extracted_meta[6] * 1.6) + (150*1024*1024)
            if modelfile_extracted_meta[7] > 1024*1024*10: #tts model tax
                if modelfile_extracted_meta[7] < 1024*1024*1024: #less than 1gb probably means outetts, which needs more vram
                    calulated_gpu_overhead += max(600*1024*1024, modelfile_extracted_meta[7] * 3)
                else:
                    calulated_gpu_overhead += max(600*1024*1024, (150*1024*1024 + modelfile_extracted_meta[7] * 1.3))
            if modelfile_extracted_meta[8] > 1024*1024*10: #embeddings model tax
                calulated_gpu_overhead += max(350*1024*1024, modelfile_extracted_meta[8] * 1.5)
            if modelfile_extracted_meta[9] > 1024*1024*10: #music llm tax
                musicoh1 = modelfile_extracted_meta[9] * 1.1 + (400*1024*1024)
            if modelfile_extracted_meta[10] > 1024*1024*10: #music dit tax
                musicoh2 = modelfile_extracted_meta[10] * 1.1 + (400*1024*1024)
            if modelfile_extracted_meta[11] > 1024*1024*10: #music vae tax
                musicoh3 = modelfile_extracted_meta[11] * 1.1
            if musiclowvram:
                calulated_gpu_overhead += max(musicoh1,musicoh2,musicoh3)
            else:
                calulated_gpu_overhead += musicoh1 + musicoh2 + musicoh3

            mem -= calulated_gpu_overhead
            mem -= unsubmitted_overhead
            mem = 0 if mem < 0 else mem

            csmul = (cs/4096) if cs >= 8192 else 1.8 if cs > 4096 else 1.2 if cs > 2048 else 1.0
            ggufmeta = modelfile_extracted_meta[1]
            if not ggufmeta or ggufmeta[0]==0: #fail to read or no layers
                sizeperlayer = fsize*csmul*0.052
                layerlimit = int(min(200,(mem-usedmem)/sizeperlayer))
            else:
                layers = ggufmeta[0]
                headcount = ggufmeta[1]
                headkvlen = (ggufmeta[2] if ggufmeta[2] > 0 else 128)
                ratio = (mem-usedmem)/(fsize*csmul*1.6*(1.0 if bbs <= 512 else 1.2))
                if headcount > 0:
                    # rubbish random formula. apply batchsize calculations if over 512
                    fattn_discount = 1.0
                    mem1 = layers*(4 if bbs <= 512 else (bbs/128))*headkvlen*cs*fattn_discount*4*1.45
                    mem2 = layers*headcount*headkvlen*cs*fattn_discount*4*1.15
                    ratio = max(ratio,(mem - reservedmem - mem1) / (fsize + mem2))
                layerlimit = min(int(ratio*layers), (layers + 1))
        layerlimit = (0 if layerlimit<=2 else layerlimit)
        return layerlimit
    except Exception:
        return 0

def detect_memory_cu(gpumem_ignore_limit_min, gpumem_ignore_limit_max):
        FetchedCUdevices = []
        FetchedCUdeviceMem = []
        FetchedCUfreeMem = []

        AMDgpu = None
        try: # Get NVIDIA GPU names
            output = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free','--format=csv,noheader'], capture_output=True, text=True, check=True, encoding='utf-8', timeout=10).stdout
            FetchedCUdevices = [line.split(",")[0].strip() for line in output.splitlines()]
            FetchedCUdeviceMem = [line.split(",")[1].strip().split(" ")[0].strip() for line in output.splitlines()]
            FetchedCUfreeMem = [line.split(",")[2].strip().split(" ")[0].strip() for line in output.splitlines()]
        except Exception:
            FetchedCUdeviceMem = []
            FetchedCUfreeMem = []
            pass
        if len(FetchedCUdevices)==0:
            try: # Get AMD ROCm GPU names and VRAM from rocminfo
                output = subprocess.run(['rocminfo'], capture_output=True, text=True, check=True, encoding='utf-8', timeout=10).stdout
                device_name = None
                current_agent_is_gpu = False
                in_pool_section = False

                for line in output.splitlines(): # read through the output line by line
                    line = line.strip()
                    if line.startswith("Agent ") and "Agent" in line:
                        # Reset state for new agent
                        device_name = None
                        current_agent_is_gpu = False
                        in_pool_section = False
                    elif line.startswith("Marketing Name:"):
                        device_name = line.split(":", 1)[1].strip() # if we find a named device, temporarily save the name
                    elif line.startswith("Device Type:") and "GPU" in line and device_name is not None:
                        # if the following Device Type is a GPU (not a CPU) then add it to devices list
                        FetchedCUdevices.append(device_name)
                        current_agent_is_gpu = True
                        AMDgpu = True
                    elif line.startswith("Device Type:") and "GPU" not in line:
                        device_name = None
                        current_agent_is_gpu = False
                    elif line.startswith("Pool Info:") and current_agent_is_gpu:
                        in_pool_section = True
                    elif in_pool_section and current_agent_is_gpu and line.startswith("Segment:") and "GLOBAL" in line and "COARSE GRAINED" in line:
                        # This is the main VRAM pool for this GPU
                        continue
                    elif in_pool_section and current_agent_is_gpu and line.startswith("Size:"):
                        # Extract VRAM size in KB and convert to MB
                        size_match = re.search(r'(\d+)\(0x[0-9a-fA-F]+\)\s*KB', line)
                        if size_match:
                            vram_kb = int(size_match.group(1))
                            vram_mb = vram_kb // 1024
                            FetchedCUdeviceMem.append(str(vram_mb))
                            in_pool_section = False

                if FetchedCUdevices and FetchedCUdeviceMem:
                    print(f"Detected AMD GPU VRAM from rocminfo: {list(zip(FetchedCUdevices, FetchedCUdeviceMem))} MB")
            except Exception:
                FetchedCUdeviceMem = []
                FetchedCUfreeMem = []
                pass
        lowestcumem = 0
        lowestfreecumem = 0
        try:
            for idx in range(0,4):
                if(len(FetchedCUdevices)>idx):
                    CUDevicesNames[idx] = FetchedCUdevices[idx]
            for idx in range(0,4):
                if(len(FetchedCUdevices)>idx):
                    if len(FetchedCUdeviceMem)>idx:
                        dmem = (int(FetchedCUdeviceMem[idx])*1024*1024) if AMDgpu else (int(FetchedCUdeviceMem[idx])*1024*1024)
                        lowestcumem = dmem if lowestcumem==0 else (dmem if dmem<lowestcumem else lowestcumem)
                    if len(FetchedCUfreeMem)>idx:
                        dmem = (int(FetchedCUfreeMem[idx])*1024*1024)
                        lowestfreecumem = dmem if lowestfreecumem==0 else (dmem if dmem<lowestfreecumem else lowestfreecumem)
        except Exception:
            lowestcumem = 0
            lowestfreecumem = 0

        return lowestcumem, lowestfreecumem


def detect_memory_vk(gpumem_ignore_limit_min, gpumem_ignore_limit_max):

        try: # Get Vulkan names
            foundVkGPU = False
            lowestvkmem = 0
            output = subprocess.run(['vulkaninfo','--summary'], capture_output=True, text=True, check=True, encoding='utf-8', timeout=10).stdout
            devicelist = [line.split("=")[1].strip() for line in output.splitlines() if "deviceName" in line]
            devicetypes = [line.split("=")[1].strip() for line in output.splitlines() if "deviceType" in line]
            idx = 0
            for dname in devicelist:
                if idx<len(VKDevicesNames):
                    VKDevicesNames[idx] = dname
                    idx += 1
            if len(devicetypes) == len(devicelist):
                idx = 0
                for dvtype in devicetypes:
                    if idx<len(VKIsDGPU):
                        typeflag = (1 if dvtype=="PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" else 0)
                        VKIsDGPU[idx] = typeflag
                        if typeflag:
                            foundVkGPU = True
                        idx += 1

            if foundVkGPU:
                try: # Try get vulkan memory (experimental)
                    output = subprocess.run(['vulkaninfo'], capture_output=True, text=True, check=True, encoding='utf-8', timeout=10).stdout
                    devicechunks = output.split("VkPhysicalDeviceMemoryProperties")[1:]
                    gpuidx = 0
                    for chunk in devicechunks:
                        heaps = chunk.split("memoryTypes:")[0].split("memoryHeaps[")[1:]
                        for heap in heaps:  # Check all heaps, not just the first one
                            if "MEMORY_HEAP_DEVICE_LOCAL_BIT" in heap and "size" in heap:
                                match = re.search(r"size\s*=\s*(\d+)", heap)
                                if match:
                                    dmem = int(match.group(1))
                                    if dmem > gpumem_ignore_limit_min and dmem < gpumem_ignore_limit_max:
                                        lowestvkmem = dmem if lowestvkmem==0 else (dmem if dmem<lowestvkmem else lowestvkmem)
                        gpuidx += 1
                except Exception: # failed to get vulkan vram
                    pass
            return lowestvkmem
        except Exception:
            pass

        return 0


def fetch_gpu_properties(testCU,testVK,testmemory=False):
    gpumem_ignore_limit_min = 1024*1024*600 #600 mb min
    gpumem_ignore_limit_max = 1024*1024*1024*300 #300 gb max

    if testCU:
        cumem, freecumem = detect_memory_cu(gpumem_ignore_limit_min, gpumem_ignore_limit_max)
        MaxMemory[0] = max(cumem,MaxMemory[0])
        MaxFreeMemory[0] = max(freecumem,MaxFreeMemory[0])
        if testmemory:
            print(f'detected CUDA memory: {cumem/(1024*1024)} MB, {freecumem/(1024*1024)} MB free')

    if testVK:
        vkmem = detect_memory_vk(gpumem_ignore_limit_min, gpumem_ignore_limit_max)
        MaxMemory[0] = max(vkmem,MaxMemory[0])
        if testmemory:
            print(f'detected Vulkan memory: {vkmem/(1024*1024)} MB')

    # Check VRAM detection after all backends have been tested
    if MaxMemory[0] < (1024*1024*256):
        print("Unable to detect VRAM.")

    return

def auto_set_backend_cli():
    fetch_gpu_properties(True,True)
    found_new_backend = False

    # check for avx2 and avx support
    is_oldpc_ver = "Use CPU" not in runopts #on oldcpu ver, default lib does not exist
    cpusupport = old_cpu_check() # 0 if has avx2, 1 if has avx, 2 if has nothing
    eligible_cuda = (cpusupport<1 and not is_oldpc_ver) or (cpusupport<2 and is_oldpc_ver)
    if not eligible_cuda:
        if cpusupport==1:
            args.noavx2 = True
        elif cpusupport==2:
            args.noavx2 = True
            args.failsafe = True

    if eligible_cuda and exitcounter < 100 and MaxMemory[0]>3500000000 and (("Use CUDA" in runopts and CUDevicesNames[0]!="") or "Use hipBLAS (ROCm)" in runopts) and any(CUDevicesNames):
        if "Use CUDA" in runopts or "Use hipBLAS (ROCm)" in runopts:
            args.usecuda = ["normal","mmq"]
            print(f"Auto Selected CUDA Backend (flag={cpusupport})\n")
            found_new_backend = True
    elif exitcounter < 100 and (1 in VKIsDGPU) and ("Use Vulkan" in runopts or "Use Vulkan (Old CPU)" in runopts):
        for i in range(0,len(VKIsDGPU)):
            if VKIsDGPU[i]==1:
                args.usevulkan = []
                print(f"Auto Selected Vulkan Backend (flag={cpusupport})\n")
                found_new_backend = True
                break
    if not found_new_backend:
        print(f"Auto Selected Default Backend (flag={cpusupport})\n")

def load_model(model_filename):
    global args, calulated_gpu_overhead, savestate_limit
    # Config files bypass argparse's choices/type checks.
    if args.lazy_mode not in ("auto", "on", "off"):
        raise ValueError("--lazy-mode must be auto, on or off")
    if type(args.moe_cache_mib) is not int or not 0 <= args.moe_cache_mib <= 2147483647:
        raise ValueError("--moe-cache-mib must be an integer between 0 and 2147483647")
    if type(args.paralleltotalcontext) is not int or not 0 <= args.paralleltotalcontext <= 2147483647:
        raise ValueError("--paralleltotalcontext must be an integer between 0 and 2147483647")
    inputs = load_model_inputs()
    inputs.lazy_mode = {"off": 0, "auto": 1, "on": 2}[args.lazy_mode]
    inputs.moe_cache_mib = args.moe_cache_mib
    inputs.model_filename = model_filename.encode("UTF-8")
    inputs.max_context_length = maxctx #initial value to use for ctx, can be overwritten
    inputs.threads = args.threads
    inputs.low_vram = True if args.lowvram else False
    inputs.no_op_offload = args.no_op_offload
    inputs.use_mmq = False if args.nommq else True
    inputs.splitmode = splitmode_choices_to_int(args.splitmode) #layer=1, row=2, tensor=3
    inputs.blasthreads = args.blasthreads
    inputs.use_mmap = args.usemmap
    inputs.use_mlock = args.usemlock
    inputs.use_direct_io = args.usedirectio
    inputs.no_host = False
    inputs.use_mtp = args.usemtp
    inputs.lora_filename = "".encode("UTF-8")
    inputs.lora_multiplier = args.loramult
    if args.lora:
        inputs.lora_filename = args.lora[0].encode("UTF-8")

    inputs.draftmodel_filename = args.draftmodel.encode("UTF-8") if (args.draftmodel and args.draftamount>0) else "".encode("UTF-8")
    inputs.draft_amount = args.draftamount
    inputs.draft_gpulayers = args.draftgpulayers
    for n in range(tensor_split_max):
        if args.draftgpusplit and n < len(args.draftgpusplit):
            inputs.draft_gpusplit[n] = float(args.draftgpusplit[n])
        else:
            inputs.draft_gpusplit[n] = 0
    inputs.mmproj_filename = args.mmproj.encode("UTF-8") if args.mmproj else "".encode("UTF-8")
    inputs.mmproj_cpu = (True if args.mmprojcpu else False)
    inputs.visionmaxres = (512 if args.visionmaxres < 512 else (2048 if args.visionmaxres > 2048 else args.visionmaxres))
    vmintk = args.visionmintokens
    vmaxtk = args.visionmaxtokens
    vmintk = -1 if vmintk<-1 else vmintk
    vmaxtk = -1 if vmaxtk<-1 else vmaxtk
    if(vmintk!=-1 or vmaxtk!=-1) and (vmintk==-1 or vmaxtk==-1): #if exactly one of the args is -1
        vmintk = max(vmintk,vmaxtk)
        vmaxtk = max(vmintk,vmaxtk)
    inputs.visionmintokens = vmintk
    inputs.visionmaxtokens = vmaxtk
    inputs.use_smartcontext = args.smartcontext
    if args.parallelrequests > 1 and not args.noshift:
        print("\nWarning: Continuous batching is enabled, so context shifting has been disabled automatically.\n")
        args.noshift = True
    inputs.use_contextshift = (0 if args.noshift else 1)
    inputs.use_fastforward = (0 if args.nofastforward else 1)
    inputs.flash_attention =  (False if args.noflashattention else True)
    if args.quantkv:
        qkvstr = str(args.quantkv).lower()
        qkvval = 0
        if qkvstr=="bf16" or qkvstr=="3": #migration for old index based values
            qkvval = 1
        elif qkvstr=="q8_0" or qkvstr=="1":
            qkvval = 2
        elif qkvstr=="q5_1":
            qkvval = 3
        elif qkvstr=="q4_0" or qkvstr=="2":
            qkvval = 4
        if args.noflashattention:
            inputs.quant_k = qkvval
            inputs.quant_v = 0 if qkvval!=1 else qkvval
            if qkvval>1:
                print("\nWarning: Quantized KV was used without flash attention! This is NOT RECOMMENDED!\nOnly K cache can be quantized, and performance can suffer.\nIn some cases, it might even use more VRAM when doing a full offload.\nYou are strongly encouraged to use flash attention if you want to use quantkv.")
        else:
            inputs.quant_k = inputs.quant_v = qkvval
    else:
        inputs.quant_k = inputs.quant_v = 0
    inputs.batchsize = args.batchsize
    inputs.ubatchsize = args.ubatchsize
    inputs.autofit = args.autofit
    inputs.autofit_tax_mb = int(args.autofitpadding) + int(calulated_gpu_overhead/(1024*1024))
    inputs.gpulayers = args.gpulayers
    if args.overridenativecontext and args.overridenativecontext>0:
        inputs.overridenativecontext = args.overridenativecontext
        inputs.rope_freq_scale = 0
        inputs.rope_freq_base = 10000
    else:
        inputs.overridenativecontext = 0
        inputs.rope_freq_scale = args.ropeconfig[0]
        if len(args.ropeconfig)>1:
            inputs.rope_freq_base = args.ropeconfig[1]
        else:
            inputs.rope_freq_base = 10000

    for n in range(tensor_split_max):
        if args.tensor_split and n < len(args.tensor_split):
            inputs.tensor_split[n] = float(args.tensor_split[n])
        else:
            inputs.tensor_split[n] = 0

    inputs.moe_experts = args.moeexperts
    inputs.no_bos_token = args.nobostoken
    inputs.load_guidance = args.enableguidance
    okv = []
    if args.overridekv and str(args.overridekv).count(",")>0 and str(args.overridekv).count("=")>1 and str(args.overridekv).count(":")==str(args.overridekv).count("="):
        okv = [x.strip() for x in str(args.overridekv).split(",")]
        okv = [item for item in okv if item and item.strip()]
    elif args.overridekv:
        okv = [args.overridekv]
    for n in range(overridekv_max):
        if not okv or n >= len(okv):
            inputs.override_kv[n] = "".encode("UTF-8")
        else:
            inputs.override_kv[n] = okv[n].encode("UTF-8")
    inputs.override_tensors = args.overridetensors.encode("UTF-8") if args.overridetensors else "".encode("UTF-8")
    inputs.moecpu = (200 if args.moecpu > 200 else args.moecpu)
    inputs.ffncpu = (200 if args.ffncpu > 200 else args.ffncpu)
    inputs.check_slowness = (not args.highpriority and os.name == 'nt' and 'Intel' in platform.processor())
    inputs.jinja_template = preloaded_custom_jinja.encode("UTF-8")
    inputs.highpriority = args.highpriority
    inputs.prevent_swa = args.noswa
    inputs.swa_padding = 0 if args.noswa else args.swapadding
    scint = int(args.smartcache)
    inputs.smartcache = False if scint<=0 else True
    sclimit = (savestate_limit_default if scint<=1 else scint)
    savestate_limit = sclimit
    inputs.smartcacheslots = sclimit
    inputs.continuous_batching_slots = args.parallelrequests if (args.parallelrequests>1) else 0
    inputs.parallel_total_context = args.paralleltotalcontext if (args.parallelrequests>1) else 0
    inputs.rpc_mode = (2 if args.rpcmode=="host" else (1 if args.rpcmode=="connect" else 0))
    inputs.rpc_targets = (args.rpctargets if args.rpcmode=="connect" else "").encode("UTF-8")

    inputs = set_backend_props(inputs)
    ret = handle.load_model(inputs)
    return ret

def coerce_ban_list(value):
    # banned tokens/strings are consumed as a list of substrings. A bare string satisfies
    # every operation there, but iterates character by character, banning single letters.
    if not value:
        return []
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if stripped.startswith('[') and stripped.endswith(']'): # a JSON array sent as a string, e.g. through gendefaults
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass
    return [value]

def normalize_sampler_order(value):
    if value is None or value == []:
        return []
    if not isinstance(value, (list, tuple)) or not 0 < len(value) <= sampler_order_max:
        return None
    if any(isinstance(sampler, bool) or not isinstance(sampler, int) or sampler < 0 or sampler >= sampler_order_max for sampler in value):
        return None
    return list(value)

def generate(genparams, stream_flag=False):
    global maxctx, args, currentusergenkey, totalgens, pendingabortkey

    prompt = genparams.get('prompt', "")
    memory = genparams.get('memory', "")
    negative_prompt = genparams.get('negative_prompt', "")
    guidance_scale = tryparsefloat(genparams.get('guidance_scale', 1.0),1.0)
    images = genparams.get('images', [])
    audio = genparams.get('audio', [])
    max_context_length = tryparseint(genparams.get('max_context_length', maxctx),maxctx)
    max_length = tryparseint(genparams.get('max_length', args.defaultgenamt),args.defaultgenamt)
    temperature = tryparsefloat(genparams.get('temperature', 0.7),0.7)
    top_k = tryparseint(genparams.get('top_k', 100),100)
    top_a = tryparsefloat(genparams.get('top_a', 0.0),0.0)
    top_p = tryparsefloat(genparams.get('top_p', 0.9),0.9)
    min_p = tryparsefloat(genparams.get('min_p', 0.0),0.0)
    typical_p = tryparsefloat(genparams.get('typical', 1.0),1.0)
    tfs = tryparsefloat(genparams.get('tfs', 1.0),1.0)
    nsigma = tryparsefloat(genparams.get('nsigma', 0.0),0.0)
    rep_pen = tryparsefloat(genparams.get('rep_pen', 1.0),1.0)
    rep_pen_range = tryparseint(genparams.get('rep_pen_range', 320),320)
    rep_pen_slope = tryparsefloat(genparams.get('rep_pen_slope', 1.0),1.0)
    presence_penalty = tryparsefloat(genparams.get('presence_penalty', 0.0),0.0)
    mirostat = tryparseint(genparams.get('mirostat', 0),0)
    mirostat_tau = tryparsefloat(genparams.get('mirostat_tau', 5.0),5.0)
    mirostat_eta = tryparsefloat(genparams.get('mirostat_eta', 0.1),0.1)
    dry_multiplier = tryparsefloat(genparams.get('dry_multiplier', 0.0),0.0)
    dry_base = tryparsefloat(genparams.get('dry_base', 1.75),1.75)
    dry_allowed_length = tryparseint(genparams.get('dry_allowed_length', 2),2)
    dry_penalty_last_n = tryparseint(genparams.get('dry_penalty_last_n', 320),320)
    dry_sequence_breakers = genparams.get('dry_sequence_breakers', [])
    xtc_threshold = tryparsefloat(genparams.get('xtc_threshold', 0.2),0.2)
    xtc_probability = tryparsefloat(genparams.get('xtc_probability', 0),0)
    sampler_order = normalize_sampler_order(genparams.get('sampler_order', [6, 0, 1, 3, 4, 2, 5]))
    seed = tryparseint(genparams.get('sampler_seed', -1),-1)
    stop_sequence = genparams.get('stop_sequence', [])
    ban_eos_token = genparams.get('ban_eos_token', False)
    stream_sse = stream_flag
    grammar = genparams.get('grammar', '')

    #translate grammar if its json
    try:
        grammarjson = json.loads(grammar)
        decoded = convert_json_to_gbnf(grammarjson)
        if decoded:
            grammar = decoded
    except Exception:
        pass
    grammar_retain_state = genparams.get('grammar_retain_state', False)
    genkey = genparams.get('genkey', '')
    trimstop = genparams.get('trim_stop', True)
    dynatemp_range = tryparsefloat(genparams.get('dynatemp_range', 0.0),0.0)
    dynatemp_exponent = tryparsefloat(genparams.get('dynatemp_exponent', 1.0),1.0)
    smoothing_factor = tryparsefloat(genparams.get('smoothing_factor', 0.0),0.0)
    smoothing_curve = tryparsefloat(genparams.get('smoothing_curve', 1.0),1.0)
    adaptive_target = tryparsefloat(genparams.get('adaptive_target', -1.0),-1.0)
    adaptive_decay = tryparsefloat(genparams.get('adaptive_decay', 0.9),0.9)
    adaptive_decay = 0.01 if adaptive_decay < 0.01 else (0.99 if adaptive_decay > 0.99 else adaptive_decay)
    if adaptive_target>0 and min_p<=0 and top_p>=1.0: #adaptive p sampler requires a truncation sampler first, force a tiny min-p
        min_p = 0.002
    logit_biases = genparams.get('logit_bias', {})
    render_special = genparams.get('render_special', False)
    banned_strings = coerce_ban_list(genparams.get('banned_strings', [])) # SillyTavern uses that name
    banned_tokens = coerce_ban_list(genparams.get('banned_tokens', banned_strings))
    bypass_eos_token = genparams.get('bypass_eos', False)
    tool_call_fix = genparams.get('_generic_tool_json_array_fix', False)
    custom_token_bans = genparams.get('custom_token_bans', '')

    for tok in custom_token_bans.split(','):
        tok = tok.strip()  # Remove leading/trailing whitespace
        if tok.isdigit():
            logit_biases[tok] = bias_min_value

    inputs = generation_inputs()
    inputs.prompt = prompt.encode("UTF-8")
    inputs.memory = memory.encode("UTF-8")
    inputs.negative_prompt = negative_prompt.encode("UTF-8")
    inputs.guidance_scale = guidance_scale

    images = images[-images_max:]
    inputs.images_len = len(images)
    inputs.images = (ctypes.c_char_p * inputs.images_len)()
    for n, item in enumerate(images):
        inputs.images[n] = item.encode("UTF-8")
    audio = audio[-audio_max:]
    inputs.audio_len = len(audio)
    inputs.audio = (ctypes.c_char_p * inputs.audio_len)()
    for n, item in enumerate(audio):
        inputs.audio[n] = item.encode("UTF-8")

    global showmaxctxwarning
    if max_context_length > maxctx:
        if showmaxctxwarning:
            print(f"\n!!! ====== !!!\n(Warning! Request max_context_length={max_context_length} exceeds allocated context size of {maxctx}. It will be reduced to fit. Consider launching with increased --contextsize to avoid issues. This message will only show once per session.)\n!!! ====== !!!")
            showmaxctxwarning = False
        max_context_length = maxctx
    rep_pen_range = max(0, min(rep_pen_range, max(1, max_context_length)))
    # Estimate the complete textual input before deciding how much of the
    # context may be used for output. Media token usage cannot be estimated by
    # token_count, so retain the more conservative limit for multimodal input.
    estimated_input_tokens = token_count_text(prompt, True)
    if estimated_input_tokens >= 0 and memory:
        memory_token_count = token_count_text(memory, False)
        estimated_input_tokens = (estimated_input_tokens + memory_token_count) if memory_token_count >= 0 else -1
    if images or audio:
        estimated_input_tokens = -1
    min_remain_hardlimit = calculate_min_remain_hardlimit(max_context_length, estimated_input_tokens)
    min_remain_softlimit = max(min(max_context_length-4, 16),int(max_context_length*0.45))
    if args.genlimit > 0 and max_length > args.genlimit:
        max_length = args.genlimit
    if max_length >= (max_context_length-min_remain_softlimit):
        if not args.quiet:
            print(f"\n!!! ====== !!!\nWarning: You are trying to generate text with max_length ({max_length}) near or exceeding max_context_length limit ({max_context_length}).\nMost of the context will be removed, and your outputs will not be very coherent.\nConsider launching with increased --contextsize to avoid issues.\n!!! ====== !!!")
        if max_length >= (max_context_length-min_remain_hardlimit):
            max_length = max_context_length-min_remain_hardlimit

    reasoning_effort = genparams.get('reasoning_effort', '')
    reasoning_effort = reasoning_effort.strip().lower() if reasoning_effort else ''
    reasoning_budget = -1
    if reasoning_effort == "none":
        reasoning_budget = 0
    elif reasoning_effort == "minimal":
        reasoning_budget = tryparseint(0.1 * max_length,-1)  # 10% of gen amount
    elif reasoning_effort == "low":
        reasoning_budget = tryparseint(0.25 * max_length,-1)  # 25% of gen amount
    elif reasoning_effort == "medium":
        reasoning_budget = tryparseint(0.5 * max_length,-1)  # 50% of gen amount
    elif reasoning_effort == "high":
        reasoning_budget = tryparseint(0.75 * max_length,-1)  # 75% of gen amount
    else:
        pass #unrestricted

    if reasoning_budget==-1 and genparams.get('thinking_budget_tokens',-1)!=-1: #lcpp compat thinking budget
        reasoning_budget = genparams.get('thinking_budget_tokens',-1)

    inputs.max_context_length = max_context_length   # this will resize the context buffer if changed
    inputs.max_length = max_length
    inputs.temperature = temperature
    inputs.top_k = top_k
    inputs.top_a = top_a
    inputs.top_p = top_p
    inputs.min_p = min_p
    inputs.typical_p = typical_p
    inputs.tfs = tfs
    inputs.nsigma = nsigma
    inputs.rep_pen = rep_pen
    inputs.rep_pen_range = rep_pen_range
    inputs.rep_pen_slope = rep_pen_slope
    inputs.presence_penalty = presence_penalty
    inputs.stream_sse = stream_sse
    inputs.dynatemp_range = dynatemp_range
    inputs.dynatemp_exponent = dynatemp_exponent
    inputs.smoothing_factor = smoothing_factor
    inputs.smoothing_curve = smoothing_curve
    inputs.adaptive_target = adaptive_target
    inputs.adaptive_decay = adaptive_decay
    inputs.grammar = grammar.encode("UTF-8")
    inputs.grammar_retain_state = grammar_retain_state
    inputs.allow_eos_token = not ban_eos_token
    inputs.bypass_eos_token = bypass_eos_token
    inputs.tool_call_fix = tool_call_fix
    inputs.render_special = render_special
    if mirostat in (1, 2):
        inputs.mirostat = mirostat
        inputs.mirostat_tau = mirostat_tau
        inputs.mirostat_eta = mirostat_eta
    else:
        inputs.mirostat = inputs.mirostat_tau = inputs.mirostat_eta = 0
    inputs.dry_multiplier = dry_multiplier
    inputs.dry_base = dry_base
    inputs.xtc_threshold = xtc_threshold
    inputs.xtc_probability = xtc_probability
    inputs.dry_allowed_length = dry_allowed_length
    inputs.dry_penalty_last_n = dry_penalty_last_n
    # Handle dry_sequence_breakers being passed as a json-encoded array of
    # strings, rather than as an array of strings itself. This is to support
    # SillyTavern, which passes sequence breakers to Oobabooga that way.
    if dry_multiplier > 0 and isinstance(dry_sequence_breakers, str):
        try:
            dry_sequence_breakers = json.loads(dry_sequence_breakers)
        except ValueError as e:
            print(f"ERROR: dry_sequence_breakers must be an array of strings or a json encoded array of strings. Could not parse '{dry_sequence_breakers}': " + str(e))
            dry_sequence_breakers = []

    if dry_multiplier <= 0 or dry_sequence_breakers is None: # prevent explicitly set to None, retain old behavior
        dry_sequence_breakers = []

    dry_sequence_breakers = dry_sequence_breakers[:dry_seq_break_max]
    inputs.dry_sequence_breakers_len = len(dry_sequence_breakers)
    inputs.dry_sequence_breakers = (ctypes.c_char_p * inputs.dry_sequence_breakers_len)()

    for n, breaker in enumerate(dry_sequence_breakers):
        inputs.dry_sequence_breakers[n] = breaker.encode("UTF-8")

    if sampler_order:
        for i, sampler in enumerate(sampler_order):
            inputs.sampler_order[i] = sampler
        inputs.sampler_len = len(sampler_order)
        global showsamplerwarning
        if showsamplerwarning and inputs.mirostat==0 and inputs.sampler_len>0 and (inputs.sampler_order[0]!=6 or inputs.sampler_order[inputs.sampler_len-1]!=5):
            print("\n(Note: Non-default sampler_order detected. Recommended sampler values are [6,0,1,3,4,2,5]. This message will only show once per session.)")
            showsamplerwarning = False
    elif sampler_order is None:
        print("ERROR: sampler_order must contain between 1 and 7 integer sampler IDs from 0 to 6. Using the default order.")
    inputs.seed = seed

    inputs.stop_sequence_len = len(stop_sequence)
    inputs.stop_sequence = (ctypes.c_char_p * inputs.stop_sequence_len)()

    for n, sequence in enumerate(stop_sequence):
        if sequence:
            inputs.stop_sequence[n] = sequence.encode("UTF-8")
        else:
            inputs.stop_sequence[n] = "".encode("UTF-8")

    bias_list = []
    try:
        if logit_biases and len(logit_biases) > 0:
            bias_list = [{"key": key, "value": value} for key, value in logit_biases.items()]
    except Exception as ex:
        print(f"Logit bias dictionary is invalid: {ex}")

    bias_list = bias_list[:logit_bias_max]
    inputs.logit_biases_len = len(bias_list)
    inputs.logit_biases = (logit_bias * inputs.logit_biases_len)()
    for n, lb in enumerate(bias_list):
        try:
            t_id = int(lb['key'])
            bias = float(lb['value'])
            t_id = -1 if t_id < 0 else t_id
            bias = (bias_max_value if bias > bias_max_value else (bias_min_value if bias < bias_min_value else bias))
            inputs.logit_biases[n] = logit_bias(t_id, bias)
        except Exception as ex:
            inputs.logit_biases[n] = logit_bias(-1, 0.0)
            print(f"Skipped unparsable logit bias:{ex}")

    if banned_tokens is None:
        banned_tokens = []
    banned_tokens = banned_tokens[:ban_token_max]
    inputs.banned_tokens_len = len(banned_tokens)
    inputs.banned_tokens = (ctypes.c_char_p * inputs.banned_tokens_len)()
    for n, tok in enumerate(banned_tokens):
        inputs.banned_tokens[n] = tok.encode("UTF-8")

    inputs.reasoning_budget = reasoning_budget

    currentusergenkey = genkey
    totalgens += 1
    #early exit if aborted

    if pendingabortkey!="" and pendingabortkey==genkey:
        print(f"\nDeferred Abort for GenKey: {pendingabortkey}")
        pendingabortkey = ""
        return {"text":"","status":-1,"stopreason":-1, "prompt_tokens":0, "completion_tokens": 0, "total_tokens": 0}
    else:
        batch_request_id = -1
        if args.parallelrequests > 1:
            try:
                batch_request_id = handle.batch_generate_submit(inputs)
            except Exception:
                batch_request_id = -1
        if batch_request_id >= 0:
            genparams['_batch_request_id'] = batch_request_id
            ret = handle.batch_generate_result(batch_request_id)
        else:
            genparams['_batch_fallback'] = True
            ret = handle.generate(inputs)
        outstr = ""
        if ret.status==1:
            outstr = ret.text.decode("UTF-8","ignore")
        if batch_request_id >= 0 and not stream_flag:
            handle.batch_generate_release(batch_request_id)
            genparams.pop('_batch_request_id', None)
            genparams.pop('_batch_expected', None)
            genparams.pop('_batch_fallback', None)
        stopseq_hit = None
        if trimstop:
            for trim_str in stop_sequence:
                sindex = outstr.find(trim_str)
                if sindex != -1 and trim_str!="":
                    outstr = outstr[:sindex]
                    stopseq_hit = trim_str
        return {"text":outstr,"status":ret.status,"stopreason":ret.stopreason,"stopseq_hit":stopseq_hit,"prompt_tokens":ret.prompt_tokens, "completion_tokens": ret.completion_tokens}

def continuous_batching_python_eligible(genparams, api_format):
    if not args.parallelrequests or args.parallelrequests <= 1 or api_format <= 0:
        return False
    model_path = str(getattr(args, "model_param", "") or "").lower()
    if model_path and not model_path.endswith(".gguf"):
        utfprint("Batching disabled due to file format",2)
        return False
    if not getattr(args, "noshift", False) or getattr(args, "smartcontext", False) or getattr(args, "draftmodel", "") or getattr(args, "usemtp", False) or getattr(args, "enableguidance", False):
        utfprint("Batching disabled due to loaded settings",2)
        return False
    if genparams.get("negative_prompt"):
        utfprint("Batching disabled due to negative prompt",2)
        return False
    if genparams.get("grammar_retain_state") or genparams.get("banned_tokens") or genparams.get("banned_strings"):
        utfprint("Batching disabled due to retained grammar or bans",2)
        return False
    return True

def sd_get_info():
    info = handle.sd_get_info()
    if info.status == 0:
        try:
            return json.loads(info.data)
        except Exception:
            print("An error occurred while decoding sd metadata info")
    else:
        print("An error occurred while getting sd metadata info")
    return {}

sampler_aliases = [
    # sd.cpp name, UI name, aliases
    ['euler',         'Euler',    'k_euler'],
    ['euler_a',       'Euler A',  'k_euler_a', 'euler a', 'euler_ancestral'],
    ['heun',          'Heun',     'k_heun'],
    ['dpm2',          'DPM2',     'k_dpm_2', 'dpm_2'],
    ['lcm',           'LCM',      'k_lcm'],
    ['dpm++2m',       'DPM++ 2M', 'k_dpmpp_2m', 'dpm++ 2m karras', 'dpm++ 2m', 'dpmpp_2m'],
    ['ddim_trailing', 'DDIM',     'ddim'],
    ['res_multistep', 'Res Multistep', 'k_res_multistep', 'res multistep'],
    ['res_2s',        'Res 2s',        'k_res_2s', 'res 2s'],
]

def sd_sampler_canonical_name(name):
    global cached_sd_info
    available = cached_sd_info.get('available_samplers', [])
    alias_map = {}
    for aliases in sampler_aliases:
        for alias in aliases:
            alias_map[alias] = aliases[0]
            alias_map[alias.lower()] = aliases[0]
    cname = alias_map.get(name.lower(), name)
    if cname in available:
        return cname
    return 'default'

def sd_sdapi_samplers():
    global cached_sd_info
    result = []
    available = set(cached_sd_info.get('available_samplers', []))
    # ensure we only advertise supported samplers
    smap = {}
    for aliases in sampler_aliases:
        if aliases[0] in available:
            smap[aliases[1]] = aliases[0:1] + aliases[2:]
            available.remove(aliases[0])
    for sampler in available:
        if sampler not in smap:
            smap[sampler] = []
    result = [{'name': k, 'aliases': v, 'options':{}}
                  for k, v in smap.items()]
    return result

def sd_build_custom_sigmas():
    """Build the canonical custom sigma lists from the gendefaults field
    `custom_sigma_aliases` (a map of scheduler name -> list of sigma values).
    Returns a dict mapping lowercase name -> list of float sigmas.
    Entries that are short/invalid, collide with a built-in scheduler, or
    duplicate an earlier entry (case-insensitively) are ignored."""
    global cached_sd_info, args
    result = {}
    gend = gendefaults_parse_meta_field(args.gendefaults or '')
    # legacy: the field used to be named 'custom_sigmas', which collides with the
    # flat sigma list accepted on the API; a dict under that name is the alias map
    custom = gend.get('custom_sigma_aliases', gend.get('custom_sigmas', {}))
    if not isinstance(custom, dict):
        print("Warning: gendefaults custom_sigma_aliases is not a dictionary, ignoring")
        return result
    builtin = {str(s).lower() for s in cached_sd_info.get('available_schedulers', [])}
    for name, values in custom.items():
        key = str(name).lower()
        if (not isinstance(values, list) or len(values) < 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)):
            print(f"Warning: gendefaults custom_sigmas entry '{name}' is not a list of at least 2 numbers, ignoring")
            continue
        try:
            sigmas = [float(v) for v in values]
        except (OverflowError, TypeError, ValueError):
            print(f"Warning: gendefaults custom_sigmas entry '{name}' contains an invalid number, ignoring")
            continue
        # sanitize inputs
        if not all(math.isfinite(v) and math.isfinite(ctypes.c_float(v).value) for v in sigmas):
            print(f"Warning: gendefaults custom_sigmas entry '{name}' contains a non-finite or out-of-range number, ignoring")
            continue
        if key in builtin:
            print(f"Warning: gendefaults custom_sigmas entry '{name}' collides with a built-in scheduler, ignoring")
            continue
        if key in result:
            print(f"Warning: gendefaults custom_sigmas entry '{name}' duplicates an earlier entry, ignoring")
            continue
        result[key] = sigmas
    return result


sd_convdirect_choices = ['off', 'vaeonly', 'full']

def sd_convdirect_option(value):
    if not value:
        value = ''
    value = value.lower()
    if value in ['disabled', 'disable', 'none', 'off', '0', '']:
        return 'off'
    elif value in ['vae', 'vaeonly']:
        return 'vaeonly'
    elif value in ['enabled', 'enable', 'on', 'full']:
        return 'full'
    raise argparse.ArgumentTypeError(f"Invalid sdconvdirect option \"{value}\". Must be one of {sd_convdirect_choices}.")

def sd_convdirect_mode(value):
    '''maps the sdconvdirect option to the stable-diffusion.cpp conv_direct_mode syntax'''
    value = sd_convdirect_option(value)
    if value == 'full':
        return 'on'
    if value == 'vaeonly':
        return 'off,vae=on'
    return 'off'

sd_quant_choices = ['off','q8','q4']

def sd_quant_option(value):
    try:
        lvl = sd_quant_choices.index(value)
        return lvl
    except Exception:
        return 0

sd_device_choices = ['CPU', 'main', '0', '1', '2', '3']

def sd_get_device_number(name):
    '''maps device name to device number'''
    if name is None: # default handling should be done by sd_resolve_device
        return None
    if not name:
        return -1
    name = name.lower()
    aliases = {"cpu": -2, "gpu": -1, "": -1, "main": -1, "default": -1}
    if name in aliases:
        return aliases[name]
    return tryparseint(name, -1)

def sd_get_device_name(value):
    '''maps device number to device name'''
    if value <= -2:
        return "CPU"
    if value == -1:
        return "main"
    return str(value)

def sd_resolve_device(name, default_=-1):
    '''maps device name to device number, handling the default device'''
    if name is None:
        name = default_
    if isinstance(name, int):
        name = str(max(name, -2))
    return sd_get_device_number(name)

def sd_get_device_override(deviceid, module=''):
    '''formats a device id and a module name in sd.cpp --backend syntax'''
    global cached_sd_info
    devices = cached_sd_info.get('devices', [])
    device_name = ''
    if deviceid <= -2:
        device_name = "CPU"
    elif deviceid >= 0 and deviceid < len(devices):
        device_name = devices[deviceid]['name']
    if device_name and module:
        result = module + '=' + device_name
    else:
        result = device_name
    return result

def sd_load_model(model_filename,vae_filename,llm_filename,clip1_filename,clip2_filename,photomaker_filename,upscaler_filename,audio_vae_filename):
    global args, cached_sd_info, cached_sd_custom_sigmas
    inputs = sd_load_model_inputs()
    inputs = set_backend_props(inputs)
    cached_sd_info = sd_get_info()
    cached_sd_custom_sigmas = sd_build_custom_sigmas()
    inputs.model_filename = model_filename.encode("UTF-8")
    thds = args.threads

    if args.sdthreads and args.sdthreads > 0:
        sdt = int(args.sdthreads)
        if sdt > 0:
            thds = sdt

    inputs.threads = thds
    inputs.quant = args.sdquant
    inputs.flash_attention = args.sdflashattention
    inputs.params_backend = b'CPU' if args.sdoffloadcpu else b''
    inputs.use_mmap = args.usemmap
    backends = [
        sd_get_device_override(sd_resolve_device(args.sdmaingpu, 'main')),
        sd_get_device_override(sd_resolve_device(args.sdclipdevice, default_sdclipdevice), 'CLIP'),
        sd_get_device_override(sd_resolve_device(args.sdvaedevice, default_sdvaedevice), 'VAE'),
    ]
    inputs.backend = ','.join([b for b in backends if b]).encode("UTF-8")
    inputs.conv_direct_mode = sd_convdirect_mode(args.sdconvdirect).encode('UTF-8')
    inputs.taesd = True if args.sdvaeauto else False
    inputs.tiled_vae_threshold = args.sdtiledvae
    inputs.vae_filename = vae_filename.encode("UTF-8")
    inputs.audio_vae_filename = audio_vae_filename.encode("UTF-8")
    inputs.llm_filename = llm_filename.encode("UTF-8")
    inputs.clip1_filename = clip1_filename.encode("UTF-8")
    inputs.clip2_filename = clip2_filename.encode("UTF-8")
    inputs.photomaker_filename = photomaker_filename.encode("UTF-8")
    inputs.upscaler_filename = upscaler_filename.encode("UTF-8")
    inputs.max_vram = str((args.sdvramlimit/1024.0) if args.sdvramlimit > 0 else '').encode('UTF-8')
    inputs.auto_fit = False

    lora_filenames, lora_multipliers = prepare_initial_lora_multipliers()
    inputs.lora_len = len(lora_filenames)
    inputs.lora_filenames = (ctypes.c_char_p * inputs.lora_len)(*lora_filenames)
    inputs.lora_multipliers = (ctypes.c_float * inputs.lora_len)(*lora_multipliers)
    # auto if no zero-weight lora, dynamic otherwise
    lora_apply_mode = 0 # auto
    if imglora_bypath:
        lora_dynamic = 1 << 3 # accept changes at runtime
        lora_cache   = 1 << 4 if imglora_cached else 0 # cache the preloaded LoRAs
        lora_apply_mode = lora_dynamic | lora_cache
    inputs.lora_apply_mode = lora_apply_mode

    inputs.img_hard_limit = args.sdclamped
    inputs.img_soft_limit = args.sdclampedsoft
    ret = handle.sd_load_model(inputs)
    return ret

def sd_oai_transform_params(genparams):
    size = genparams.get('size') or ''
    pattern = r'^\D*(\d+)x(\d+)$'
    match = re.fullmatch(pattern, size)
    if match:
        width = int(match.group(1))
        height = int(match.group(2))
        genparams["width"] = width
        genparams["height"] = height
    return genparams

def sd_oai_transform_edit_params(genparams):
    genparams = sd_oai_transform_params(genparams)
    images = genparams.pop("image", None)
    if images is None:
        images = genparams.pop("image[]", None)
    if images and not isinstance(images, list):
        images = [images]
    images = [img for img in (images or []) if img]
    if images:
        genparams["init_images"] = []
        extra_images = genparams.get("extra_images", images)
        if not isinstance(extra_images, list):
            extra_images = [extra_images]
        genparams["extra_images"] = extra_images
    if not genparams.get("denoising_strength"):
        genparams["denoising_strength"] = 0.6
    return genparams

def sd_comfyui_tranform_params(genparams):
    promptobj = genparams.get('prompt', None)
    if promptobj and isinstance(promptobj, dict):
        for node_id, node_data in promptobj.items():
            class_type = node_data.get("class_type","")
            if class_type == "KSampler" or class_type == "KSamplerAdvanced":
                inp = node_data.get("inputs",{})

                # sampler settings from this node
                genparams["seed"] = inp.get("seed", -1)
                genparams["steps"] = inp.get("steps", 20)
                genparams["cfg_scale"] = inp.get("cfg", 5)
                genparams["sampler_name"] = inp.get("sampler_name", "euler")
                genparams["scheduler"] = inp.get("scheduler", "default")

                pos = inp.get("positive",[]) #positive prompt node
                neg = inp.get("negative",[]) #negative prompt node
                latentimg = inp.get("latent_image",[]) #image size node

                if latentimg and isinstance(latentimg, list) and len(latentimg) > 0:
                    temp = promptobj.get(str(latentimg[0]), {}) #now, this may be a VAEEncode or EmptyLatentImage
                    nodetype = temp.get("class_type", "") #if its a VAEEncode, it will have pixels
                    temp = temp.get('inputs', {})
                    if nodetype=="VAEEncode" and lastuploadedcomfyimg!="": #img2img
                        genparams["init_images"] = [lastuploadedcomfyimg]
                    genparams["width"] = temp.get("width", 512)
                    genparams["height"] = temp.get("height", 512)
                if neg and isinstance(neg, list) and len(neg) > 0:
                    temp = promptobj.get(str(neg[0]), {})
                    temp = temp.get('inputs', {})
                    genparams["negative_prompt"] = temp.get("text", "")
                if pos and isinstance(pos, list) and len(pos) > 0:
                    temp = promptobj.get(str(pos[0]), {})
                    temp = temp.get('inputs', {})
                    genparams["prompt"] = temp.get("text", "")
                    break
        if genparams.get("prompt","")=="": #give up, set generic prompt
            genparams["prompt"] = "high quality"
    else:
        print("Warning: ComfyUI Payload Missing!")
    return genparams

# json with top-level dict
def parse_json_object(value, field, silent=False):
    if not value:
        return None
    broken = False
    if isinstance(value, str):
        retry = False
        try: # Try parsing as-is
            value = json.loads(value)
            retry = False
        except json.JSONDecodeError:
            retry = True

        if retry and ":" in value: # Try wrapping in braces for loose key/value strings
            try:
                value = json.loads(f"{{{value}}}")
                retry = False
            except json.JSONDecodeError:
                retry = True

        if retry and '\\"' in value:  #try handle double escape
            try:
                tmp = json.loads(f"\"{value}\"")
                value = json.loads(tmp)
                retry = False
            except json.JSONDecodeError:
                retry = True

        if retry:
            broken = True
    if isinstance(value, dict):
        return value
    elif broken:
        if value:
            try:
                import ast
                # Convert JS literals to Python literals
                fixed = re.sub(r'\btrue\b', 'True', value)
                fixed = re.sub(r'\bfalse\b', 'False', fixed)
                fixed = re.sub(r'\bnull\b', 'None', fixed)
                value = ast.literal_eval(fixed)
                if value and isinstance(value, dict):
                    return value
            except Exception:
                pass
        if not silent:
            print(f"Warning: couldn't parse {field} field.")
    else:
        if not silent:
            print(f"Warning: {field} field - not a JSON object.")
    return None

def gendefaults_parse_meta_field(value):
    alias_map = {
        'cfg-scale': 'cfg_scale',
        'guidance': 'distilled_guidance',
        'sampler': 'sampler_name',
        'sampling-method': 'sampler_name',
        'timestep-shift': 'shifted_timestep',
        'flow-shift': 'flow_shift',
        'cache-mode': 'cache_mode',
        'cache-options': 'cache_options',
        # match sd.cpp flag
        'cache-option': 'cache_options',
        'cache_option': 'cache_options',
        'extra-sample-args': 'extra_sample_args',
        'ref-image-args': 'ref_image_args',
    }
    parsed = parse_json_object(value, 'gendefaults') or {}
    result = {}
    # First pass: apply aliases only if canonical key is not explicitly present
    for key, value in parsed.items():
        canonical = alias_map.get(key, key)
        if canonical not in parsed:
            result[canonical] = value
    result.update(parsed)  # Second pass: explicit keys override aliases
    return result

def sd_upscale(genparams):
    init_images = genparams.get("image", "")
    inputs = sd_upscale_inputs()
    inputs.init_images = init_images.encode("UTF-8")
    inputs.upscaling_resize = tryparseint(genparams.get("upscaling_resize", 2),2) # how many times to upscale
    ret = handle.sd_upscale(inputs)
    data_main = ""
    if ret.status==1:
        data_main = ret.data.decode("UTF-8","ignore")
    return data_main

def sanitize_lora_list(sdlora):
    if not sdlora:
        sdlora = []
    elif isinstance(sdlora, str):
        sdlora = [sdlora]
    elif not isinstance(sdlora, list):
        sdlora = []
    return sdlora

def sanitize_lora_multipliers(sdloramult):
    if sdloramult is None:
        sdloramult = [1.0]
    elif not isinstance(sdloramult, list):
        sdloramult = [sdloramult]
    sdloramult = [tryparsefloat(m, 0.) for m in sdloramult]
    return sdloramult

def prepare_initial_lora_multipliers():
    res_paths = []
    res_multipliers = []
    num_loras = len(imglora_preload)
    if num_loras > lora_filenames_max:
        print(f'Warning: more than {lora_filenames_max} preloaded LoRAs, extra ones will be ignored')
        num_loras = lora_filenames_max
    for info in imglora_preload[:num_loras]:
        res_paths.append(info['fullpath'].encode("UTF-8"))
        res_multipliers.append(info['multiplier'])
    return res_paths, res_multipliers

def prepare_lora_multipliers_backend(request_list, imglora_bypath):
    req_dedup = {}
    for r in request_list:
        if not isinstance(r, dict):
            continue
        path = r.get('path')
        multiplier = tryparsefloat(r.get('multiplier'), 0.)
        if not path or not isinstance(path, str) or not multiplier:
            continue
        info = imglora_bypath.get(path)
        if info:
            fullpath = info["fullpath"]
            req_dedup[fullpath] = req_dedup.get(fullpath, 0.) + multiplier
    res_paths = []
    res_multipliers = []
    for fullpath, multiplier in req_dedup.items():
        if multiplier != 0.0:
            res_paths.append(fullpath.encode("UTF-8"))
            res_multipliers.append(multiplier)
    # enforce lora_filenames_max
    max_requests = lora_filenames_max - len(imglora_preload)
    if len(res_paths) > max_requests:
        msg_preloaded = ""
        if len(imglora_preload) > 0:
            msg_preloaded = f" (including {len(imglora_preload)} preloaded)"
        print(f'Warning: more than {lora_filenames_max} requested LoRAs{msg_preloaded}, extra ones will be ignored')
        res_paths = res_paths[:max_requests]
        res_multipliers = res_multipliers[:max_requests]
    return res_paths, res_multipliers

def prepare_lora_multipliers(request_list):
    return prepare_lora_multipliers_backend(request_list, imglora_bypath)

def mk_sdapi_lora_list(imglora_bypath):
    return [
        {'name': info['name'], 'path': info['path']}
            for info in imglora_bypath.values()
                if not info.get('fixed')
    ]

def extract_loras_from_prompt(prompt):
    pattern = r'<lora:([^:>]+):([^>]+)>'
    lora_data = []
    matches = list(re.finditer(pattern, prompt))
    for match in matches:
        raw_path = match.group(1)
        raw_mul = match.group(2)
        try:
            mul = float(raw_mul)
        except ValueError:
            continue
        is_high_noise = False
        prefix = "|high_noise|"
        if raw_path.startswith(prefix):
            raw_path = raw_path[len(prefix):]
            is_high_noise = True
        item = {'name': raw_path, 'multiplier': mul}
        if is_high_noise:
            item["is_high_noise"] = is_high_noise
        lora_data.append(item)
        prompt = prompt.replace(match.group(0), "", 1)
    return prompt, lora_data

def lora_map_name_to_path(request_list):
    result = []
    for req in request_list:
        out = dict(req)
        name = out.pop('name')
        path = imglora_name2path.get(name)
        if not path:
            print(f'LoRA {name} not found')
            continue
        info = imglora_bypath.get(path)
        if info:
            out['path'] = info['path']
            result.append(out)
    return result

def sdcpp_native_to_genparams(request):
    """Flatten the native sd.cpp image schema into KoboldCpp's image schema."""
    if not isinstance(request, dict):
        raise ValueError("request body must be a JSON object")
    sample = request.get('sample_params') or {}
    sample = sample if isinstance(sample, dict) else {}
    guidance = sample.get('guidance') or {}
    guidance = guidance if isinstance(guidance, dict) else {}
    ref_image_args = request.get('ref_image_args') or ''
    if request.get('increase_ref_index'):
        ref_image_args = ','.join(x for x in (ref_image_args, 'ref_index_mode=increase') if x)
    return {
        'prompt': str(request.get('prompt') or ''),
        'negative_prompt': str(request.get('negative_prompt') or ''),
        'clip_skip': request.get('clip_skip', -1),
        'width': request.get('width', 512),
        'height': request.get('height', 512),
        'denoising_strength': request.get('strength', 0.75),
        'seed': request.get('seed', -1),
        'init_images': [request['init_image']] if request.get('init_image') else [],
        'mask': request.get('mask_image') or '',
        'extra_images': request.get('ref_images') or [],
        'lora': request.get('lora') or [],
        'ref_image_args': ref_image_args,
        'sampler_name': sample.get('sample_method', 'default'),
        'scheduler': sample.get('scheduler', 'default'),
        'steps': sample.get('sample_steps', 20),
        'eta': sample.get('eta'),
        'shifted_timestep': sample.get('shifted_timestep'),
        'flow_shift': sample.get('flow_shift'),
        'custom_sigmas': sample.get('custom_sigmas') or [],
        'extra_sample_args': sample.get('extra_sample_args', ''),
        'cfg_scale': guidance.get('txt_cfg', 5),
        'distilled_guidance': guidance.get('distilled_guidance'),
        'cache_mode': request.get('cache_mode', ''),
        'cache_options': request.get('cache_option', ''),
    }

def sdcpp_capabilities():
    loaded = not (friendlysdmodelname == "inactive" or fullsdmodelpath == "")
    if autoswapmode and imageName is not None:
        loaded = True
    max_side = tryparseint(getattr(args, 'sdclamped', 0), 0) if args is not None else 0
    max_side = max_side if max_side > 0 else 8192
    defaults = {'width': 512, 'height': 512, 'strength': 0.75, 'seed': -1,
                'sample_params': {'sample_method': 'default', 'scheduler': 'default',
                                  'sample_steps': 20, 'guidance': {'txt_cfg': 5}}}
    features = {'init_image': True, 'mask_image': True, 'ref_images': True,
                'lora': bool(imglora_bypath), 'cache': True,
                'cancel_generating': True, 'preview': True}
    model_name = imageName if autoswapmode and imageName is not None else friendlysdmodelname
    model_name = os.path.basename(model_name) if model_name else ''
    return {
        'model': {'name': model_name, 'stem': model_name, 'path': ''} if loaded else {},
        'runtime': sdcpp_model_status(),
        'current_mode': 'img_gen',
        'supported_modes': ['img_gen'] if loaded else [],
        'defaults': defaults,
        'output_formats': ['png'],
        'features': features,
        'defaults_by_mode': {'img_gen': defaults},
        'output_formats_by_mode': {'img_gen': ['png']},
        'features_by_mode': {'img_gen': features},
        'samplers': list(cached_sd_info.get('available_samplers', [])),
        'schedulers': list(cached_sd_info.get('available_schedulers', [])) + list(cached_sd_custom_sigmas.keys()),
        'loras': [dict(item, display_path=item['path']) for item in mk_sdapi_lora_list(imglora_bypath)],
        'upscalers': [],
        'upscale': False,
        'preview_modes': ['none', 'proj'],
        'limits': {
            'min_width': 64, 'max_width': max_side,
            'min_height': 64, 'max_height': max_side,
            'max_batch_count': 1, 'max_queue_size': 0,
            'max_upscale_width': 0, 'max_upscale_height': 0,
        },
    }

def sdcpp_model_status():
    loaded = not (friendlysdmodelname == 'inactive' or fullsdmodelpath == '')
    loaded = loaded or bool(autoswapmode and imageName is not None)
    return {
        'state': 'ready' if loaded else 'empty', 'recipe': None,
        'models': {'model': 'koboldcpp-current'} if loaded else {},
        'error': None, 'origin': 'command_line', 'revision': 1,
        'load_elapsed_seconds': 0 if loaded else None,
    }

def sd_generate(genparams):
    global maxctx, args, currentusergenkey, totalgens, pendingabortkey, chatcompl_adapter, cached_sd_custom_sigmas

    job_timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    forced_negprompt = genparams.get("add_sd_negative_prompt", "")
    forced_posprompt = genparams.get("add_sd_prompt", "")
    forced_steplimit = tryparseint(genparams.get("add_sd_step_limit",80),80)
    forced_maxcfg = tryparsefloat(genparams.get("add_sd_cfg_limit",25),25)
    allow_remove_limits = tryparseint(genparams.get("remove_limits",0),0)

    prompt = genparams.get("prompt", "high quality")
    negative_prompt = genparams.get("negative_prompt", "")
    def build_prompt(prompt, forced):
        # truncate before the forced prompt to ensure it can't be "pushed away" by long inputs
        prompt = prompt.encode('utf-8')[:3000].decode("UTF-8", errors='ignore') #for now, limit sd image gen prompts to 3000 chars
        return ", ".join([prompt, forced])
    prompt = build_prompt(prompt, forced_posprompt)
    negative_prompt = build_prompt(negative_prompt, forced_negprompt)
    init_images_arr = genparams.get("init_images", [])
    init_images = ("" if (not init_images_arr or len(init_images_arr)==0 or not init_images_arr[0]) else init_images_arr[0])
    init_images = strip_base64_prefix(init_images)
    mask = strip_base64_prefix(genparams.get("mask", ""))
    video_start_frame = strip_base64_prefix(genparams.get("video_start_frame", ""))
    video_end_frame = strip_base64_prefix(genparams.get("video_end_frame", ""))
    flip_mask = genparams.get("inpainting_mask_invert", 0)
    denoising_strength = tryparsefloat(genparams.get("denoising_strength", 0.6),0.6)
    cfg_scale = tryparsefloat(genparams.get("cfg_scale", 5),5)
    distilled_guidance = tryparsefloat(genparams.get("distilled_guidance", None), None)
    shifted_timestep = tryparseint(genparams.get("shifted_timestep", None), None)
    kcpp_params = genparams.get("kcpp_extra_args", {})
    kcpp_params = kcpp_params.get("params", {}) if isinstance(kcpp_params, dict) else {}
    kcpp_params = kcpp_params if isinstance(kcpp_params, dict) else {}
    flow_shift = tryparsefloat(kcpp_params.get("flow_shift", genparams.get("flow_shift", None)), None)
    sample_steps = tryparseint(genparams.get("steps", 20),20)
    width = tryparseint(genparams.get("width", 512),512)
    height = tryparseint(genparams.get("height", 512),512)
    seed = tryparseint(genparams.get("seed", -1),-1)
    if seed < 0:
        seed = random.randint(100000, 999999)
    sample_method = (genparams.get("sampler_name") or "default")
    scheduler = (genparams.get("scheduler") or "default").lower()
    custom_sigmas = genparams.get("custom_sigmas") or cached_sd_custom_sigmas.get(scheduler)
    extra_sample_args = str(genparams.get("extra_sample_args") or "")
    ref_image_args = str(genparams.get("ref_image_args") or "").strip()
    clip_skip = tryparseint(genparams.get("clip_skip", -1),-1)
    eta = tryparsefloat(genparams.get("eta", None), None)
    vid_req_frames = tryparseint(genparams.get("frames", 1),1)
    vid_req_frames = 1 if (not vid_req_frames or vid_req_frames < 1) else vid_req_frames
    vid_fps = tryparseint(genparams.get("fps", 16),16)
    video_output_type = genparams.get("video_output_type", 0)
    cache_mode = str(genparams.get("cache_mode", ""))
    cache_options = str(genparams.get("cache_options", ""))
    extra_images_arr = genparams.get("extra_images", [])
    extra_images_arr = ([] if not extra_images_arr else extra_images_arr)
    extra_images_arr = [img for img in extra_images_arr if img not in (None, "")]

    audio_refs_arr = [img for img in extra_images_arr if isinstance(img, str) and img.startswith("data:audio")]
    extra_images_arr = [img for img in extra_images_arr if not (isinstance(img, str) and img.startswith("data:audio"))]
    audio_refs_arr = [strip_base64_prefix(aud) for aud in audio_refs_arr]

    extra_images_arr = extra_images_arr[:extra_images_max]
    lora_filenames, lora_multipliers = prepare_lora_multipliers(genparams.get("lora", []))

    #clean vars
    cfg_scale = (1 if cfg_scale < 1 else (forced_maxcfg if cfg_scale > forced_maxcfg else cfg_scale))
    if distilled_guidance is not None and (distilled_guidance < 0 or distilled_guidance > 100):
        distilled_guidance = None # fall back to the default
    if shifted_timestep is not None and (shifted_timestep < 0 or shifted_timestep > 1000):
        shifted_timestep = None # fall back to the default
    if flow_shift is not None and flow_shift < 0:
        flow_shift = None # fall back to the default
    sample_steps = (1 if sample_steps < 1 else (forced_steplimit if sample_steps > forced_steplimit else sample_steps))
    if custom_sigmas is not None:
        # custom sigmas fully determine the schedule; ignore the requested step count
        sample_steps = len(custom_sigmas) - 1
    vid_req_frames = (1 if vid_req_frames < 1 else (480 if vid_req_frames > 480 else vid_req_frames))
    vid_fps = (16 if vid_fps < 16 else (32 if vid_fps > 32 else vid_fps))

    swap_refimg = (True if tryparseint(genparams.get("send_as_refimg", 0),0) else False)
    if swap_refimg and init_images and init_images != "" and not mask:
        if not video_start_frame:
            video_start_frame = init_images
        extra_images_arr = [init_images] + extra_images_arr
        init_images = ""

    inputs = sd_generation_inputs()
    inputs.prompt = prompt.encode("UTF-8")
    inputs.negative_prompt = negative_prompt.encode("UTF-8")
    inputs.init_images = init_images.encode("UTF-8")
    inputs.mask = "".encode("UTF-8") if not mask else mask.encode("UTF-8")
    inputs.video_start_frame = "".encode("UTF-8") if not video_start_frame else video_start_frame.encode("UTF-8")
    inputs.video_end_frame = "".encode("UTF-8") if not video_end_frame else video_end_frame.encode("UTF-8")
    inputs.extra_images_len = len(extra_images_arr)
    inputs.extra_images = (ctypes.c_char_p * inputs.extra_images_len)()
    for n, estr in enumerate(extra_images_arr):
        extra_image = strip_base64_prefix(estr)
        inputs.extra_images[n] = extra_image.encode("UTF-8")
    inputs.ref_audios_len = len(audio_refs_arr)
    inputs.ref_audios = (ctypes.c_char_p * inputs.ref_audios_len)()
    for n, aud in enumerate(audio_refs_arr):
        inputs.ref_audios[n] = aud.encode("UTF-8")
    inputs.flip_mask = flip_mask
    inputs.cfg_scale = cfg_scale
    if distilled_guidance is not None:
        inputs.distilled_guidance = distilled_guidance
    inputs.denoising_strength = (0 if denoising_strength < 0 else (1 if denoising_strength > 1 else denoising_strength))
    if shifted_timestep is not None:
        inputs.shifted_timestep = shifted_timestep
    if flow_shift is not None:
        inputs.flow_shift = flow_shift
    inputs.sample_steps = sample_steps
    inputs.width = width
    inputs.height = height
    inputs.seed = ((seed + 2**31) % 2**32) - 2**31
    inputs.sample_method = sd_sampler_canonical_name(sample_method).encode("UTF-8")
    inputs.scheduler = scheduler.encode("UTF-8")
    inputs.custom_sigmas_count = len(custom_sigmas) if custom_sigmas is not None else 0
    if custom_sigmas is not None:
        inputs.custom_sigmas = (ctypes.c_float * len(custom_sigmas))(*custom_sigmas)
    inputs.eta = -1.0 if eta is None else eta
    inputs.extra_sample_args = extra_sample_args.encode("UTF-8")
    inputs.clip_skip = clip_skip
    inputs.vid_req_frames = vid_req_frames
    inputs.vid_fps = vid_fps
    inputs.video_output_type = video_output_type
    inputs.remove_limits = allow_remove_limits
    inputs.ref_image_args = ref_image_args.encode("UTF-8")
    inputs.circular_x = tryparseint(genparams.get("circular_x",0),0)
    inputs.circular_y = tryparseint(genparams.get("circular_y",0),0)
    inputs.cache_mode = cache_mode.encode("UTF-8")
    inputs.cache_options = cache_options.encode("UTF-8")
    inputs.upscale = (True if tryparseint(genparams.get("enable_hr", 0),0) else False)
    inputs.lora_len = len(lora_filenames)
    inputs.lora_filenames = (ctypes.c_char_p * inputs.lora_len)(*lora_filenames)
    inputs.lora_multipliers = (ctypes.c_float * inputs.lora_len)(*lora_multipliers)

    ret = handle.sd_generate(inputs)
    data_main = ""
    data_extra = ""
    final_frame = ""
    info = {}
    animated = False
    if ret.status==1:
        data_main = ret.data.decode("UTF-8","ignore")
        data_extra = ret.data_extra.decode("UTF-8","ignore")
        final_frame = ret.final_frame.decode("UTF-8","ignore")
        info = json.loads(ret.info.decode("UTF-8","ignore"))
        animated = True if ret.animated else False
    info["job_timestamp"] = job_timestamp
    return {"animated": animated, "data":data_main, "data_extra":data_extra, "final_frame":final_frame, "info": info}

def sd_get_ongoing_generation_info():
    info = handle.sd_get_ongoing_generation_info()
    if info.status == 0:
        try:
            return json.loads(info.data)
        except Exception:
            print("An error occurred while decoding sd ongoing generation info")
    else:
        print("An error occurred while getting sd ongoing generation info")
    return {}

def sdcpp_get_job(job_id):
    with image_recovery_lock:
        current = copy.deepcopy(sdcpp_current_job) if sdcpp_current_job else None
        last = copy.deepcopy(sdcpp_last_job) if sdcpp_last_job else None
    if current and current['id'] == job_id:
        handle.sd_request_ongoing_generation_preview()
        info = sd_get_ongoing_generation_info()
        step, steps = info.get('step', 0), info.get('steps', 0)
        elapsed = int(info.get('elapsed_time', 0) * 1000)
        current['progress'] = {
            'stage': {'conditioning': 'conditioning', 'diffusing': 'sampling',
                      'decoding': 'vae_decode'}.get(info.get('status'), 'preparing'),
            'detail': '', 'pass': 0, 'completed': step, 'total': steps,
            'unit': 'steps', 'stage_elapsed_ms': elapsed, 'elapsed_ms': elapsed,
        }
        current['preview'] = ({'pass': 1, 'step': step, 'total_steps': steps,
                               'b64_json': info['preview']} if info.get('preview') else None)
        return current
    return last if last and last['id'] == job_id else None

def sdcpp_cancel_job(job_id):
    with image_recovery_lock:
        if not sdcpp_current_job or sdcpp_current_job['id'] != job_id:
            return None
        sdcpp_current_job['cancel_requested'] = True
        job = copy.deepcopy(sdcpp_current_job)
    handle.sd_abort_generation()
    return job

def parse_query_bool(parsed_dict, key, default=False):
    value = parsed_dict.get(key, [default])
    if isinstance(value, list):
        value = value[0] if value else default
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    value = str(value).strip().lower()
    if value in ('1', 'true', 'yes', 'on'):
        return True
    if value in ('0', 'false', 'no', 'off'):
        return False
    return default

def build_a1111_progress_response(
    status: str,
    step_count: int = 0,
    total_steps: int = 0,
    elapsed_time: float = 0.0,
    current_image: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Maps generation state from the backend to the AUTOMATIC1111 ProgressResponse format.

    :param status: one of 'idle', 'conditioning', 'diffusing', 'vae'
    :param step_count: current sampling step
    :param total_steps: total sampling steps for the job
    :param elapsed_time: seconds since the generation started
    :param current_image: base64 encoded string of the preview image, or None
    """

    # "idle" state signature from A1111
    progress = 0.0
    eta_relative = 0.0
    state = {
        "job_count": 0,
        "job_no": 0,
        "sampling_step": 0,
        "sampling_steps": 0,
        "interrupted": False,
        "skipped": False
    }
    textinfo = None

    if status != 'idle':

        # single job (queue is client-side)
        state["job_count"] = 1
        state["job_no"] = 0
        state["sampling_step"] = step_count
        state["sampling_steps"] = total_steps

        # calculate progress estimate: fixed portion allocated to conditioning,
        # and decoding estimate based on the total number of steps
        conditioning_progress = 0.03
        decoding_steps = 0.8
        effective_total = total_steps + decoding_steps

        progress_per_step = (1.0 - conditioning_progress) / effective_total if effective_total > 0 else 0.0

        if status == 'conditioning':
            # A1111 sets progress to > 0.0 during initialization to show activity
            # and avoid dividing by zero in the ETA calculation later.
            progress = conditioning_progress
            textinfo = "Status: conditioning"
        elif status == 'diffusing':
            progress = conditioning_progress + (step_count * progress_per_step)
            textinfo = f"Status: diffusing, Step: {step_count}/{total_steps}"
        elif status == 'decoding':
            # A1111 sets this as a fixed 0.99, but we keep it proportional
            progress = conditioning_progress + (total_steps * progress_per_step)
            textinfo = "Status: decoding"
        else:
            # shouldn't happen
            progress = 0.99

        # note A1111 caps progress below 1.0 until the final image is actually
        # returned by the blocking txt2img endpoint, preventing the progress bar
        # from jumping to 100% early

        eta_relative = (elapsed_time / progress) - elapsed_time

    return {
        "progress": round(progress, 4),
        "eta_relative": round(eta_relative, 2),
        "state": state,
        "current_image": current_image,
        "textinfo": textinfo
    }

def a1111_progress_response(preview=False):
    if preview:
        handle.sd_request_ongoing_generation_preview()
    status = sd_get_ongoing_generation_info()
    result = build_a1111_progress_response(
        status.get('status', 0),
        status.get('step', 0),
        status.get('steps', 1),
        status.get('elapsed_time', 0),
        preview and status.get('preview') or None)
    return result

def whisper_load_model(model_filename, aligner_filename=""):
    global args
    inputs = whisper_load_model_inputs()
    inputs.model_filename = model_filename.encode("UTF-8")
    inputs.aligner_filename = aligner_filename.encode("UTF-8") if aligner_filename else b""
    inputs = set_backend_props(inputs)
    ret = handle.whisper_load_model(inputs)
    return ret

def transcription_requests_timestamps(genparams):
    value = genparams.get("return_timestamps", False)
    explicit = value is True or (isinstance(value, str) and value.strip().lower() in ("1", "true", "yes", "on"))
    return explicit or bool(str(genparams.get("transcript", "") or "").strip())

def whisper_generate_result(genparams):
    global args
    prompt = genparams.get("prompt", "")
    audio_data = genparams.get("audio_data", "")
    if audio_data.startswith("data:audio"):
        audio_data = audio_data.split(",", 1)[1]
    inputs = whisper_generation_inputs()
    inputs.prompt = prompt.encode("UTF-8")
    inputs.audio_data = audio_data.encode("UTF-8")
    lc = genparams.get("langcode", genparams.get("language", "auto"))
    lc = lc.strip() if (lc and lc.strip()) else "auto"
    inputs.langcode = lc.encode("UTF-8")
    inputs.suppress_non_speech = genparams.get("suppress_non_speech", False)
    audiocpp_options = {}
    for key in ("max_tokens", "audio_chunk_mode", "audio_chunk_duration_sec",
                "keep_tags", "enable_itn", "target_language", "punc",
                "preserve_punctuation", "return_timestamps",
                "clamp_timestamps_to_audio", "text_normalization",
                "star_frequency", "merge_threshold_sec"):
        if key in genparams and genparams[key] is not None:
            audiocpp_options[key] = genparams[key]
    supplied_transcript = str(genparams.get("transcript", "") or "").strip()
    if supplied_transcript:
        audiocpp_options["alignment_transcript"] = supplied_transcript
    if transcription_requests_timestamps(genparams):
        audiocpp_options["return_timestamps"] = True
        audiocpp_options.setdefault("clamp_timestamps_to_audio", True)
        audiocpp_options.setdefault("preserve_punctuation", True)
    inputs.audiocpp_extra_params_json = json.dumps(audiocpp_options).encode("UTF-8")
    ret = handle.whisper_generate(inputs)
    result = {"status": ret.status, "text": ""}
    if ret.status==1:
        result["text"] = ret.data.decode("UTF-8","ignore")
    if ret.metadata_json:
        try:
            result.update(json.loads(ret.metadata_json.decode("UTF-8", "ignore")))
        except (ValueError, TypeError):
            pass
    return result

def whisper_generate(genparams):
    return whisper_generate_result(genparams).get("text", "")

def tts_load_model(ttc_model_filename,cts_model_filename):
    global args
    inputs = tts_load_model_inputs()
    inputs.ttc_model_filename = ttc_model_filename.encode("UTF-8") if ttc_model_filename else "".encode("UTF-8")
    inputs.cts_model_filename = cts_model_filename.encode("UTF-8") if cts_model_filename else "".encode("UTF-8")
    inputs.gpulayers = (999 if args.ttsgpu else 0)
    inputs.flash_attention = (False if args.noflashattention else True)
    thds = args.threads
    if args.ttsthreads and args.ttsthreads > 0:
        ttst = int(args.ttsthreads)
        if ttst > 0:
            thds = ttst
    inputs.threads = thds
    inputs.ttsmaxlen = args.ttsmaxlen
    inputs = set_backend_props(inputs)
    ret = handle.tts_load_model(inputs)
    return ret

def tts_prepare_voice_json(jsonstr):
    try:
        if not jsonstr:
            return None
        parsed_json = json.loads(jsonstr)
        txt = parsed_json.get("text","")
        items = parsed_json.get("words",[])
        processed = ""
        if txt=="" or not items or len(items)<1:
            return None
        for item in items:
            word = item.get("word","")
            duration = item.get("duration","")
            codes = item.get("codes",[])
            codestr = ""
            for c in codes:
                codestr += f"<|{c}|>"
            processed += f"{word}<|t_{duration:.2f}|><|code_start|>{codestr}<|code_end|>\n"
        return {"phrase":txt.strip()+".","voice":processed.strip()}
    except Exception:
        return None

def tts_extract_instruction(x):
    match = re.match(r'^\[([^\]]+)\]\s*(.+)$', x, re.DOTALL)
    if match:
        instruction = match.group(1)
        x1 = match.group(2)
        return x1, (instruction if instruction else "")
    return x, ""

def tts_generate(genparams):
    global args, voicebank, voice_transcript_cache, voicelist
    prompt = genparams.get("input", genparams.get("text", ""))
    prompt = prompt.strip()
    voice = 1
    speaker_json = tts_prepare_voice_json(genparams.get("speaker_json","")) #handle custom json voices
    voicestr = genparams.get("voice", genparams.get("speaker_wav", ""))
    oai_voicemap = ["alloy","onyx","echo","nova","shimmer"] # map to kcpp defaults
    q3tts_voicemap = ["aiden","serena","ono_anna","ryan","sohee","eric","dylan","vivian","uncle_fu"]
    voice_mapping = voicelist
    normalized_voice = voicestr.strip().lower() if voicestr else ""
    if normalized_voice.endswith(".wav"):
        normalized_voice = normalized_voice[:-4]
    if normalized_voice in voice_mapping:
        voice = voice_mapping.index(normalized_voice) + 1
    elif normalized_voice in oai_voicemap:
        voice = oai_voicemap.index(normalized_voice) + 1
    elif normalized_voice in q3tts_voicemap:
        voice = q3tts_voicemap.index(normalized_voice) + 1
    else:
        voice = simple_lcg_hash(voicestr.strip()) if voicestr else 1
    inputs = tts_generation_inputs()
    inputs.custom_speaker_voice = normalized_voice.encode("UTF-8")
    # OpenAI's /v1/audio/speech schema calls this field `instructions`.
    # Keep KoboldCpp's historical singular spelling as a compatibility alias.
    ttsinstruction = genparams.get("instructions", "")
    if not isinstance(ttsinstruction, str) or not ttsinstruction:
        legacy_instruction = genparams.get("instruction", "")
        ttsinstruction = legacy_instruction if isinstance(legacy_instruction, str) else ""
    ttslang = genparams.get("language", "en")
    # if no instruction provided, extract from text
    if not ttsinstruction:
        prompt, ttsinstruction = tts_extract_instruction(prompt)
    inputs.speaker_instruction = ttsinstruction.encode("UTF-8")
    inputs.language = ttslang.encode("UTF-8")
    response_format_mp3 = True if (genparams.get("response_format")=="mp3") else False
    inputs.use_mp3 = genparams.get("use_mp3", response_format_mp3)
    inputs.prompt = prompt.encode("UTF-8")
    inputs.speaker_seed = voice
    aseed = -1
    try:
        aseed = int(genparams.get("seed", -1))
    except Exception:
        aseed = -1
    inputs.audio_seed = aseed
    if speaker_json:
        inputs.custom_speaker_text = speaker_json.get("phrase","").encode("UTF-8")
        inputs.custom_speaker_data = speaker_json.get("voice","").encode("UTF-8")
        inputs.speaker_seed = 100
    else:
        inputs.custom_speaker_text = "".encode("UTF-8")
        inputs.custom_speaker_data = "".encode("UTF-8")
    reference_audio = voicebank.get(voicestr,"") #for cloned voices in qwen3tts
    if reference_audio and reference_audio.startswith("data:audio"):
        reference_audio = reference_audio.split(",", 1)[1]
    inputs.reference_audio = reference_audio.encode("UTF-8")
    inputs.reference_text = genparams.get("reference_text", "").encode("UTF-8")
    audiocpp_option_names = (
        "exaggeration", "guidance_scale", "temperature", "repetition_penalty",
        "min_p", "top_p", "top_k", "flow_guidance_scale", "max_tokens",
        "max_new_tokens", "do_sample", "stop_on_eos", "num_inference_steps",
        "text_chunk_size", "text_chunk_mode", "preset", "voice_id", "eos_bias",
        "min_tokens", "template_name", "instruct", "emotion",
        "x_vector_only_mode", "subtalker_do_sample", "subtalker_temperature",
        "subtalker_top_k", "subtalker_top_p", "stream_chunk_policy",
        "stream_frames_per_event")
    audiocpp_options = {
        key: genparams[key] for key in audiocpp_option_names
        if key in genparams and isinstance(genparams[key], (str, int, float, bool))
    }
    # Retain the original case for Audio.cpp families with named voices while
    # leaving the longstanding normalized field unchanged for legacy models.
    audiocpp_options["__kcpp_voice"] = voicestr.strip()
    inputs.audiocpp_extra_params_json = json.dumps(audiocpp_options).encode("UTF-8")
    if (handle.tts_requires_reference_text(inputs) and
            handle.whisper_is_speech_model_loaded()):
        reference_text = voice_transcript_cache.get(reference_audio, "")
        if not reference_text:
            print("Reference text missing; transcribing the TTS reference audio with Whisper...")
            reference_text = whisper_generate({"audio_data": reference_audio, "language": "auto"}).strip()
            if reference_text:
                voice_transcript_cache[reference_audio] = reference_text
        if reference_text:
            inputs.reference_text = reference_text.encode("UTF-8")
    ret = handle.tts_generate(inputs)
    outstr = ""
    if ret.status==1:
        outstr = ret.data.decode("UTF-8","ignore")
    return outstr

def embeddings_load_model(model_filename):
    global args
    inputs = embeddings_load_model_inputs()
    inputs.model_filename = model_filename.encode("UTF-8")
    inputs.gpulayers = (999 if args.embeddingsgpu else 0)
    inputs.flash_attention = (False if args.noflashattention else True)
    inputs.threads = args.threads
    inputs.use_mmap = args.usemmap
    inputs.embeddingsmaxctx = (args.embeddingsmaxctx if args.embeddingsmaxctx else args.contextsize) # for us to clamp to contextsize if embeddingsmaxctx unspecified
    inputs = set_backend_props(inputs)
    ret = handle.embeddings_load_model(inputs)
    return ret

def embeddings_generate(genparams):
    global args
    prompts = []
    if isinstance(genparams.get('input',[]), list):
        prompts = genparams.get('input',[])
    else:
        prompt = genparams.get("input", "")
        if prompt:
            prompts.append(prompt)

    tokarrs = []
    tokcnt = 0
    for prompt in prompts:
        tokarr = []
        tmpcnt = 0
        try:
            inputs = embeddings_generation_inputs()
            inputs.prompt = prompt.encode("UTF-8")
            inputs.truncate = genparams.get('truncate', True)
            ret = handle.embeddings_generate(inputs)
            if ret.status==1:
                outstr = ret.data.decode("UTF-8","ignore")
                tokarr = json.loads(outstr) if outstr else []
                tmpcnt = ret.count
        except Exception as e:
            tokarr = []
            tmpcnt = 0
            print(f"Error: {e}")
        tokarrs.append(tokarr)
        tokcnt += tmpcnt
    return {"count":tokcnt, "data":tokarrs}

def music_load_model(musicllm,musicembedding,musicdiffusion,musicvae):
    global args, musicllmmodelpath
    inputs = music_load_model_inputs()
    inputs.musicllm_filename = musicllm.encode("UTF-8")
    inputs.musicembedding_filename = musicembedding.encode("UTF-8")
    inputs.musicdiffusion_filename = musicdiffusion.encode("UTF-8")
    inputs.musicvae_filename = musicvae.encode("UTF-8")
    inputs.lowvram = True if args.musiclowvram else False
    inputs = set_backend_props(inputs)
    ret = handle.music_load_model(inputs)
    musicllmmodelpath = musicllm if ret else ""
    return ret

def music_generate_codes(genparams):
    global args
    input_json = json.dumps(genparams)
    inputs = music_generation_inputs()
    inputs.is_planner_mode = True
    inputs.stereo = genparams.get('stereo', True)
    response_format_mp3 = True if (genparams.get("response_format")=="mp3") else False
    inputs.use_mp3 = genparams.get("use_mp3", response_format_mp3)
    inputs.gen_codes =  genparams.get('gen_codes', False)
    inputs.rewrite_caption =  genparams.get('rewrite_caption', True)
    inputs.input_json = input_json.encode("UTF-8")
    inputs.music_reference_audio_data = "".encode("UTF-8")
    ret = handle.music_generate(inputs)
    outstr = ""
    if ret.status==1:
        outstr = ret.music_output_json.decode("UTF-8","ignore")
        outstr = json.dumps(json.loads(outstr))
    return outstr

def music_generate_audio(genparams):
    global args
    input_json = json.dumps(genparams)
    inputs = music_generation_inputs()
    inputs.is_planner_mode = False
    inputs.stereo = genparams.get('stereo', True)
    response_format_mp3 = True if (genparams.get("response_format")=="mp3") else False
    inputs.use_mp3 = genparams.get("use_mp3", response_format_mp3)
    inputs.gen_codes =  genparams.get('gen_codes', False)
    inputs.rewrite_caption =  genparams.get('rewrite_caption', True)
    inputs.input_json = input_json.encode("UTF-8")
    refaudio = genparams.get('music_reference_audio_data', None)
    inputs.music_reference_audio_data = (refaudio.encode("UTF-8") if (refaudio and refaudio!="") else "".encode("UTF-8"))
    ret = handle.music_generate(inputs)
    outstr = ""
    if ret.status==1:
        outstr = ret.data.decode("UTF-8","ignore")
    return outstr

def tokenize_ids(countprompt,tcaddspecial):
    # The native result points into a shared vector; keep it locked until copied.
    with token_count_lock:
        rawcountdata = handle.token_count(countprompt.encode("UTF-8"),tcaddspecial)
        count = rawcountdata.count
        hardlimit = (2**31) - 1
        countlimit = count if (count>=0 and count<=hardlimit) else 0
        if count > hardlimit:
            utfprint("Warning: TokenCount exceeds max limit.")
        # the above protects the server in case the count limit got corrupted
        countdata = [rawcountdata.ids[i] for i in range(countlimit)]
    return countdata

def token_count_text(countprompt,tcaddspecial):
    # Count without copying the shared token ID vector when only its size is needed.
    with token_count_lock:
        rawcountdata = handle.token_count(countprompt.encode("UTF-8"),tcaddspecial)
        count = rawcountdata.count
    hardlimit = (2**31) - 1
    if count < 0 or count > hardlimit:
        utfprint("Warning: TokenCount exceeds max limit.")
        return -1
    return count

def calculate_min_remain_hardlimit(max_context_length, input_token_count):
    # Small inputs (<25% max ctx) may use up to 80% of context for generation. For larger or unknown inputs, max allowed is 65% instead
    min_remain_ratio = 0.2 if 0 <= input_token_count < max_context_length * 0.25 else 0.35
    return max(min(max_context_length-4, 16), int(max_context_length*min_remain_ratio))

def detokenize_ids(tokids,addspecial):
    tokidslen = len(tokids)
    detokstr = ""
    if tokidslen > 0 and tokidslen < 65536:
        inputs = detokenize_inputs()
        inputs.count = tokidslen
        inputs.special = addspecial
        inputs.ids = (ctypes.c_int * tokidslen)()
        for i, cid in enumerate(tokids):
            inputs.ids[i] = cid
        # The native function writes a shared string; serialize calls and copying.
        with detokenize_lock:
            detok = handle.detokenize(inputs)
            detokstr = ctypes.string_at(detok).decode("UTF-8","ignore")
    return detokstr

def _websearch_url(url):
    """Validate a public HTTP(S) target and preserve existing URL escapes."""
    import ipaddress
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("expected an HTTP(S) URL")
    if parts.username is not None or parts.password is not None:
        raise ValueError("credentials in URLs are not allowed")
    hostname = parts.hostname.rstrip('.').encode('idna').decode('ascii')
    port = parts.port or (443 if parts.scheme == "https" else 80)
    addresses = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise ValueError("local and private network URLs are not allowed")
    netloc = f"[{hostname}]" if ':' in hostname else hostname
    if parts.port is not None:
        netloc += f":{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, netloc,
        urllib.parse.quote(parts.path, safe="/%:@!$&'()*+,;=-._~"),
        urllib.parse.quote(parts.query, safe="%/:?@!$&'()*+,;=-._~"), ""))


def _websearch_fetch(url, random_agent=False):
    """Fetch bounded HTML/plain text, honoring the server's encoding."""
    class PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
        max_redirections = 5

        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return super().redirect_request(req, fp, code, msg, headers, _websearch_url(newurl))

    try:
        url = _websearch_url(url)
        if not os.environ.get('SSL_CERT_DIR') and not nocertify and os.name != 'nt':
            os.environ['SSL_CERT_DIR'] = '/etc/ssl/certs'
        user_agent = 'Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)'
        if random_agent:
            user_agent = random.choice([
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_2) Gecko/20100101 Firefox/114.0",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/109.0.0.0 Safari/537.36",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.1823.79 Safari/537.36 Edg/114.0.1823.79",
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/117.0.5938.132 Safari/537.36",
            ])
        user_agents = [user_agent,
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/109.0.0.0 Safari/537.36"]
        opener = urllib.request.build_opener(PublicRedirectHandler())
        for attempt, current_agent in enumerate(user_agents):
            request = urllib.request.Request(url, headers={
                "User-Agent": current_agent,
            })
            try:
                with opener.open(request, timeout=20) as response:
                    content_type = response.headers.get_content_type().lower()
                    if content_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                        raise ValueError(f"unsupported content type: {content_type}")
                    limit = 4 * 1024 * 1024
                    body = response.read(limit + 1)
                    if len(body) > limit:
                        raise ValueError(f"page exceeds {limit} bytes")
                    charset = response.headers.get_content_charset()
                    if not charset and content_type != "text/plain":
                        # Older pages sometimes declare the encoding only in a meta tag.
                        match = re.search(br'<meta\b[^>]*\bcharset\s*=\s*[\x22\x27\s]*([\w-]+)', body[:4096], re.I)
                        charset = match.group(1).decode('ascii') if match else None
                    try:
                        text = body.decode(charset or 'utf-8-sig', errors='replace')
                    except LookupError:
                        text = body.decode('utf-8-sig', errors='replace')
                    return text, content_type
            except urllib.error.HTTPError:
                if attempt + 1 == len(user_agents):
                    raise
    except Exception as e:
        utfprint(f"WebSearch fetch failed for {url}: {e}", 1)
        return "", ""


def _websearch_parse_results(source, search_url):
    """Keep each title, actual link and optional snippet in the same record."""
    from html.parser import HTMLParser

    class ResultsParser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.results = []
            self.current = None
            self.field = None
            self.field_tag = None
            self.field_depth = 0
            self.is_ad = False

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            classes = (attrs.get('class') or '').split()
            if 'result' in classes:
                self.current = None
                self.field = None
                self.is_ad = 'result--ad' in classes
            if self.is_ad:
                return
            if self.field and tag in {'br', 'div', 'p'}:
                self.handle_data(' ')
            if tag == 'a' and 'result__a' in classes:
                self.current = {"title": "", "url": attrs.get('href') or '', "desc": "", "content": ""}
                self.results.append(self.current)
                self.field, self.field_tag, self.field_depth = 'title', tag, 1
            elif 'result__snippet' in classes and self.current is not None:
                self.field, self.field_tag, self.field_depth = 'desc', tag, 1
            elif self.field and tag == self.field_tag:
                self.field_depth += 1

        def handle_endtag(self, tag):
            if self.field and tag in {'div', 'p'}:
                self.handle_data(' ')
            if self.field and tag == self.field_tag:
                self.field_depth -= 1
                if self.field_depth == 0:
                    self.field = None

        def handle_data(self, data):
            if self.field and self.current is not None:
                self.current[self.field] += data

    parser = ResultsParser()
    parser.feed(source)
    parser.close()
    results, seen = [], set()
    for result in parser.results:
        try:
            if not result['url']:
                continue
            url = urllib.parse.urljoin(search_url, result['url'])
            parts = urllib.parse.urlsplit(url)
            if parts.hostname in {'duckduckgo.com', 'www.duckduckgo.com', 'html.duckduckgo.com'}:
                url = urllib.parse.parse_qs(parts.query).get('uddg', [url])[0]
            parts = urllib.parse.urlsplit(url)
            if parts.scheme not in {'http', 'https'} or not parts.hostname:
                continue
            url = urllib.parse.urlunsplit(parts._replace(fragment=''))
            result['title'] = ' '.join(result['title'].split())
            result['desc'] = ' '.join(result['desc'].split())
            if not result['title'] or url in seen:
                continue
            result['url'] = url
            results.append(result)
            seen.add(url)
        except ValueError:
            continue
    return results


def _websearch_extract_text(source):
    """Adapt the agent's HTML-to-text converter, preserving paragraph boundaries."""
    from html.parser import HTMLParser

    class TextExtractor(HTMLParser):
        block_tags = {'address', 'article', 'aside', 'blockquote', 'br', 'div', 'dl', 'dt', 'dd', 'form',
                      'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'header', 'hr', 'li', 'main',
                      'ol', 'p', 'pre', 'section', 'table', 'tr', 'ul'}
        ignored_tags = {'head', 'script', 'style', 'noscript', 'template', 'svg', 'nav', 'footer',
                        'button', 'select', 'textarea'}
        void_tags = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta',
                     'param', 'source', 'track', 'wbr'}

        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.parts = []
            self.stack = []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            # HTML permits omitting </head>; HTMLParser does not close it for us.
            if tag == 'body':
                self.stack.clear()
            ignored = (bool(self.stack and self.stack[-1][1]) or tag in self.ignored_tags
                       or 'hidden' in attrs or (attrs.get('aria-hidden') or '').lower() == 'true'
                       or bool(re.search(r'(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b',
                                         attrs.get('style') or '', re.I)))
            if not ignored:
                if tag in self.block_tags:
                    self.parts.append('\n\n')
                elif tag in {'td', 'th'}:
                    self.parts.append(' ')
            if tag not in self.void_tags:
                self.stack.append((tag, ignored))

        def handle_endtag(self, tag):
            if tag in self.block_tags and not (self.stack and self.stack[-1][1]):
                self.parts.append('\n\n')
            for i in range(len(self.stack) - 1, -1, -1):
                if self.stack[i][0] == tag:
                    del self.stack[i:]
                    break

        def handle_data(self, data):
            if not (self.stack and self.stack[-1][1]):
                # Source-code newlines are spaces, not paragraph breaks.
                self.parts.append(re.sub(r'\s+', ' ', data))

    parser = TextExtractor()
    parser.feed(source)
    parser.close()
    text = ''.join(parser.parts).replace('\u00ad', '').replace('\u200b', '')
    return '\n\n'.join(' '.join(block.split()) for block in text.split('\n\n') if block.strip())


def _websearch_excerpt(text, query, title, desc, max_chars=2800):
    """Rank overlapping passages; snippets need not be contiguous or verbatim."""
    import unicodedata
    from bisect import bisect_left, bisect_right

    # Character tokens also allow matching scripts that do not use spaces.
    token_pattern = re.compile(r'[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]|'
                               r'[^\W_\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]+', re.UNICODE)
    stopwords = set('a an and are as at be been but by can for from had has have he her his how i '
                    'in is it its of on or our she that the their them there these they this to '
                    'was we were what when where which who will with you your'.split())

    def tokens(value):
        return [m.group() for m in token_pattern.finditer(unicodedata.normalize('NFKC', value).casefold())]

    # Normalize each source token separately so offsets still address readable text.
    matches = list(token_pattern.finditer(text))
    if not matches:
        return ''
    words = [unicodedata.normalize('NFKC', m.group()).casefold() for m in matches]
    offsets = [m.start() for m in matches]
    desc_words = tokens(desc)
    targets = [set(tokens(value)) - stopwords for value in (desc, query, title)]
    if not any(targets):
        return ''
    all_targets = set.union(*targets)
    desc_pairs = set(zip(desc_words, desc_words[1:]))
    # Start at paragraphs as well as inside long paragraphs; overlap prevents
    # a match near a window boundary from being lost.
    starts = set(range(0, len(words), 80))
    starts.update(bisect_left(offsets, pos) for pos in range(0, len(text), max(1, max_chars // 2)))
    starts.update(bisect_right(offsets, m.end() - 1) for m in re.finditer(r'\n\s*\n', text))
    best_score, best_span = 0, None
    for start in sorted(starts):
        if start >= len(words):
            continue
        end = min(start + 360, bisect_right(offsets, offsets[start] + max_chars - 1))
        while end > start and matches[end - 1].end() - offsets[start] > max_chars:
            end -= 1
        if end <= start:
            continue
        window = words[start:end]
        present = set(window) - stopwords
        counts = [len(present & target) for target in targets]
        coverage = [count / len(target) if target else 0 for count, target in zip(counts, targets)]
        # Keep the DDG snippet when a fetched page has no credible supporting text.
        snippet_match = counts[0] >= min(3, len(targets[0])) and coverage[0] >= 0.5
        query_match = counts[1] >= min(2, len(targets[1])) and coverage[1] >= 0.6
        if not (snippet_match or query_match):
            continue
        phrase_score = len(desc_pairs & set(zip(window, window[1:]))) / max(1, len(desc_pairs))
        score = 3 * coverage[0] + 2 * coverage[1] + coverage[2] + phrase_score
        # Prefer less surrounding noise when two passages have equal coverage.
        score += 0.1 * len(present & all_targets) / max(1, len(present))
        if score > best_score:
            best_score, best_span = score, (offsets[start], matches[end - 1].end())
    if best_span is None:
        return ''
    start, end = best_span
    # Include punctuation, but stop before the next word or the size limit.
    while end < len(text) and end - start < max_chars and not text[end].isalnum():
        end += 1
    return text[start:end].strip()


# Performs a web search using DuckDuckGo and extracts relevant passages from the top results.
def websearch(query):
    global websearch_lastquery, websearch_lastresponse
    query = ' '.join(query.split())
    query = query.encode('utf-8', errors='ignore')[:500].decode('utf-8', errors='ignore').strip()
    if not query:
        return []
    if query == websearch_lastquery:
        print("\nReturning cached websearch...")
        return websearch_lastresponse
    utfprint("\nPerforming new websearch...", 1)
    search_url = 'https://html.duckduckgo.com/html/?q=' + urllib.parse.quote_plus(query)
    try:
        search_html, _ = _websearch_fetch(search_url, random_agent=True)
        results = _websearch_parse_results(search_html, search_url)[:6]
        if not results:
            utfprint("WebSearch returned no results (the search engine may be unavailable or blocking requests).", 1)
            return []

        def enrich(result):
            try:
                source, content_type = _websearch_fetch(result['url'])
                text = source if content_type == 'text/plain' else _websearch_extract_text(source)
                result['content'] = _websearch_excerpt(text, query, result['title'], result['desc'])
                reason = ('page text' if result['content'] else 'fetch failed' if not source else
                          'no visible text' if not text else 'no qualifying passage')
                utfprint(f"WebSearch {result['url']}: {len(text)} extracted characters, "
                         f"{len(result['content'])} excerpt characters ({reason})", 0)
            except Exception as e:
                utfprint(f"WebSearch extraction failed for {result['url']}: {e}", 1)
            return result

        with ThreadPoolExecutor(max_workers=3) as executor:
            enriched = list(executor.map(enrich, results[:3]))
            if sum(bool(result['content']) for result in enriched) < 3:
                enriched.extend(executor.map(enrich, results[3:]))
        # Prefer usable pages, then retain search rank among the three selected results.
        selected = sorted(range(len(enriched)), key=lambda i: (not bool(enriched[i]['content']), i))[:3]
        results = [enriched[i] for i in sorted(selected)]
    except Exception as e:
        utfprint(f"WebSearch failed: {e}", 1)
        return []
    websearch_lastquery = query
    websearch_lastresponse = results
    return results

def get_koboldcpp_websearch_mcp_tool():
    return {
        "name": KOBOLDCPP_WEBSEARCH_MCP_TOOL_NAME,
        "description": "Search the web and return relevant results with excerpts from their pages.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The web search query.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }

def call_koboldcpp_websearch_mcp(request_id, callparams):
    arguments = callparams.get("arguments", {})
    query = arguments.get("query") if isinstance(arguments, dict) else None
    if not isinstance(query, str) or not query.strip():
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {
                "code": -32602,
                "message": "Invalid arguments: 'query' must be a non-empty string",
            },
        }
    results = websearch(query)
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {
            "content": [{
                "type": "text",
                "text": json.dumps(results, ensure_ascii=False),
            }],
            "structuredContent": {"results": results},
        },
    }

def is_port_in_use(portNum):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1)
            return s.connect_ex(('localhost', portNum)) == 0
    except Exception:
        return True

def is_ipv6_supported():
    try:
        # Attempt to create an IPv6 socket
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        sock.close()
        return True
    except Exception:
        return False

def coerce_tool_argtypes(tool_calls: list, tool_list: list) -> list:
    if not tool_calls or not tool_list:
        return tool_calls

    schema_map = {}
    for tool in tool_list:
        try:
            if tool.get("type") == "function":
                func = tool.get("function", {})
                name = func.get("name", "")
                props = func.get("parameters", {}).get("properties", {})
            else:
                name = tool.get("name", "")
                props = tool.get("parameters", {}).get("properties", {})
            if name:
                schema_map[name] = props
        except Exception:
            continue

    def coerce_value(val, prop_type):
        if val is None:
            return val
        try:
            if prop_type == "integer":
                return val if isinstance(val, int) else int(val)
            elif prop_type == "number":
                return val if isinstance(val, (int, float)) else float(val)
            elif prop_type == "boolean":
                if isinstance(val, bool):
                    return val
                if isinstance(val, str):
                    if val.lower() in ("true", "1", "yes"):
                        return True
                    if val.lower() in ("false", "0", "no"):
                        return False
                if isinstance(val, int):
                    return bool(val)
                return val
            elif prop_type == "string":
                return val if isinstance(val, str) else str(val) if val is not None else val
            elif prop_type == "array":
                if isinstance(val, list):
                    return val
                if isinstance(val, str):
                    try:
                        parsed = json.loads(val)
                        return parsed if isinstance(parsed, list) else [parsed]
                    except Exception:
                        return [val]
                if isinstance(val, (set, tuple)):
                    return list(val)
                return [val]
            elif prop_type == "object":
                if isinstance(val, dict):
                    return val
                if isinstance(val, str):
                    try:
                        parsed = json.loads(val)
                        return parsed if isinstance(parsed, dict) else val
                    except Exception:
                        return val
                return val
            elif prop_type == "null":
                return None
        except (ValueError, TypeError, AttributeError):
            pass
        return val

    result = []
    for call in tool_calls:
        try:
            if "function" in call:
                name = call["function"].get("name", "")
                arguments = call["function"].get("arguments", {})
            else:
                name = call.get("name", "")
                arguments = call.get("arguments", {})

            props = schema_map.get(name, {})
            if props and isinstance(arguments, dict):
                coerced = {}
                for key, val in arguments.items():
                    prop_schema = props.get(key, {})
                    prop_type = prop_schema.get("type")
                    # handle anyOf/oneOf for nullable types like {"anyOf": [{"type": "string"}, {"type": "null"}]}
                    if prop_type is None:
                        for combiner in ("anyOf", "oneOf"):
                            options = prop_schema.get(combiner, [])
                            for option in options:
                                t = option.get("type")
                                if t and t != "null":
                                    prop_type = t
                                    break
                            if prop_type: # Found a type, stop looking in other combiners
                                break
                    try:
                        coerced[key] = coerce_value(val, prop_type)
                    except Exception:
                        coerced[key] = val
                if "function" in call:
                    call = {**call, "function": {**call["function"], "arguments": coerced}}
                else:
                    call = {**call, "arguments": coerced}
        except Exception:
            pass
        result.append(call)

    return result

def toolcall_to_normalized_json(text,start_tag,end_tag,required_match_txt): #convert weird formats into standard tool call json
    global cached_chat_template
    text = text.strip()
    def parse_muse_glimmer(text: str) -> str:
        results = []
        for invoke in re.finditer(
            r'<atem:invoke\s+name=["\']?([^"\'>\s]+)["\']?>(.*?)</atem:invoke>',
            text, re.DOTALL
        ):
            fn_name = invoke.group(1).strip()
            params = {}
            for p in re.finditer(
                r'<atem:parameter\s+name=["\']?([^"\'>\s]+)["\']?>(.*?)</atem:parameter>',
                invoke.group(2), re.DOTALL
            ):
                val = p.group(2)
                try:
                    params[p.group(1).strip()] = json.loads(val)
                except Exception:
                    params[p.group(1).strip()] = val
            results.append({"name": fn_name, "arguments": params})
        if not results:
            return text
        return json.dumps(results) if len(results) > 1 else json.dumps(results[0])

    def parse_qwen35(text: str) -> str:
        fn_match = re.search(r"<function=(.*?)>", text)
        if not fn_match:
            return text
        fn_name = fn_match.group(1).strip()
        params = {}
        param_blocks = re.findall(r"<parameter=(.*?)>(.*?)</parameter>", text, re.DOTALL)
        for key, value in param_blocks:
            key = key.strip()
            if not key: # Models may emit an empty parameter tag for no-argument tools.
                continue
            params[key] = value.strip()
        return json.dumps({"name": fn_name, "arguments": params})
    def parse_tagged_arguments(text: str, prefix="arg") -> str:
        text = text.strip()
        # The function name precedes the tagged key/value pairs.
        fn_match = re.match(r"^\s*([^\<\s]+)", text)
        if not fn_match:
            return text
        fn_name = fn_match.group(1).strip()
        # Extract all key/value pairs
        keys = re.findall(fr"<{prefix}_key>(.*?)</{prefix}_key>", text, re.DOTALL)
        values = re.findall(fr"<{prefix}_value>(.*?)</{prefix}_value>", text, re.DOTALL)
        params = {}
        for i in range(min(len(keys), len(values))):
            params[keys[i].strip()] = values[i].strip()
        return json.dumps({"name": fn_name, "arguments": params})
    def parse_deepseek_r1_sep(text: str) -> str:
        text = re.sub(r'<｜tool▁calls▁begin｜>(.*?)<｜tool▁calls▁end｜>', r'\1',
                    text, flags=re.DOTALL).strip()
        sep = '<｜tool▁sep｜>'
        if sep not in text:
            return text
        parts = [p.strip() for p in text.split(sep) if p.strip()]
        results = []
        for part in parts:
            lines = part.split('\n', 1)
            fn_name = lines[0].strip()
            args_block = lines[1] if len(lines) > 1 else '{}'
            args_block = re.sub(r'^```(?:json)?\s*', '', args_block.strip())
            args_block = re.sub(r'\s*```$', '', args_block.strip())
            try:
                results.append({"name": fn_name, "arguments": json.loads(args_block)})
            except Exception:
                pass
        if not results:
            return text
        return json.dumps(results) if len(results) > 1 else json.dumps(results[0])
    def parse_minimax(text: str) -> str:
        results = []
        for invoke in re.finditer(
            r'<invoke\s+name=["\']?([^"\'>\s]+)["\']?>(.*?)</invoke>',
            text, re.DOTALL
        ):
            fn_name = invoke.group(1).strip()
            params = {}
            for p in re.finditer(
                r'<parameter\s+name=["\']?([^"\'>\s]+)["\']?>(.*?)</parameter>',
                invoke.group(2), re.DOTALL
            ):
                val = p.group(2).strip()
                try:
                    params[p.group(1).strip()] = json.loads(val)
                except Exception:
                    params[p.group(1).strip()] = val
            results.append({"name": fn_name, "arguments": params})
        if not results:
            return text
        return json.dumps(results) if len(results) > 1 else json.dumps(results[0])
    def parse_gemma4(text: str) -> str:
        if text.startswith("call:"):
            text = text[len("call:"):]
        if '<|"|>' in text:
            text = text.replace('<|"|>', '!$$REAL_QUOTE$$!')
            text = text.replace('\\', '\\\\')
            text = text.replace('"', '\\"')
            text = text.replace('!$$REAL_QUOTE$$!','"')
        fn_match = re.match(r'^([a-zA-Z_][a-zA-Z0-9_.-]*)\{(.*)\}$', text.strip(), re.DOTALL) # extract fn name
        if not fn_match:
            return text
        fn_name = fn_match.group(1)
        body = fn_match.group(2).strip()
        body = '{' + body + '}'
        if not body:
            return json.dumps({"name": fn_name, "arguments": {}})
        try:   # Try to parse body as JSON object by wrapping it
            args = json.loads(body,strict=False)
            return json.dumps({"name": fn_name, "arguments": args})
        except Exception:
            pass
        normalized = fix_unquoted_keys(body)
        try:
            args = json.loads(normalized,strict=False)
            return json.dumps({"name": fn_name, "arguments": args})
        except Exception:
            pass
        # Invalid arguments are not a tool call. In particular, do not let the
        # generic JSON extractor mistake fragments of embedded code for calls.
        return ""

    def parse_gpt_oss(text: str) -> str:
        fn_match = re.search(r'functions\.([a-zA-Z_][a-zA-Z0-9_]*)', text)
        if not fn_match:
            return text
        fn_name = fn_match.group(1).strip()
        msg_split = text.split('<|message|>', 1)
        if len(msg_split) < 2:
            return text
        args_block = msg_split[1].strip()
        try:
            args = json.loads(args_block)
        except Exception:
            return text
        return json.dumps({"name": fn_name, "arguments": args})

    def parse_lfm25(text: str) -> str:
        text = text.replace('<|tool_call_start|>', '')
        text = text.replace('<|tool_call_end|>', '')
        text = text.strip()
        try:
            import ast
            node = ast.parse(text, mode="eval").body
            calls = node.elts if isinstance(node, ast.List) else [node]
            results = []
            for call in calls:
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                    return text
                args = {
                    kw.arg: ast.literal_eval(kw.value)
                    for kw in call.keywords
                    if kw.arg is not None
                }
                results.append({"name": call.func.id, "arguments": args})
            return json.dumps(results if len(results) > 1 else results[0])
        except Exception:
            return text

    def parse_cohere2moe(text: str) -> str:
        text = text.strip()
        try:
            calls = json.loads(text)
        except Exception:
            return text
        if isinstance(calls, dict):
            calls = [calls]
        if not isinstance(calls, list):
            return text
        results = []
        for call in calls:
            if not isinstance(call, dict):
                continue
            fn_name = call.get("tool_name") or call.get("name")
            args = call.get("parameters", call.get("arguments", {}))
            if not fn_name:
                continue
            results.append({"name": fn_name,"arguments": args if isinstance(args, dict) else {}})
        if not results:
            return text
        return json.dumps(results) if len(results) > 1 else json.dumps(results[0])

    # gemma4 takes precedence, since it can contain valid json fragments
    if end_tag=="<tool_call|>":
        return parse_gemma4(text)

    if start_tag=="<|tool_call_start|>" and end_tag=="<|tool_call_end|>" and cached_chat_template and (required_match_txt is None or required_match_txt in cached_chat_template):
        return parse_lfm25(text)

    if start_tag=="<|START_ACTION|>" and end_tag=="<|END_ACTION|>" and cached_chat_template and (required_match_txt is None or required_match_txt in cached_chat_template):
        return parse_cohere2moe(text)

    if start_tag=="<tool_calls>" and end_tag=="</tool_calls>" and cached_chat_template and (required_match_txt is None or required_match_txt in cached_chat_template):
        return extract_json_from_string(text, True) #apriel is json

    #if we are already valid JSON, return
    check_ok = extract_json_from_string(text, True)
    if check_ok and len(check_ok)>0:
        return text #is valid JSON or parsable

    for prefix in ("arg", "param"): # GLM and Xing tagged arguments
        if f"<{prefix}_key>" in text and f"<{prefix}_value>" in text:
            return parse_tagged_arguments(text, prefix)

    if "<function=" in text: # handle qwen3.5
        return parse_qwen35(text)

    if "<invoke " in text: #minimax
        return parse_minimax(text)

    if "<atem:invoke " in text: #muse glimmer
        return parse_muse_glimmer(text)

    if '<｜tool▁sep｜>' in text: #deepseek
        return parse_deepseek_r1_sep(text)

    if ' ' not in text and '\n' not in text: # handle glm without args
        return parse_tagged_arguments(text)

    if 'functions.' in text and "commentary" in start_tag:  # handle GPT-OSS
        return parse_gpt_oss(text)

    return text #fallback

def native_parse_toolcall_tags(text: str, genparams: dict) -> list:
    global cached_chat_template, cached_jinja_kwargs
    if not text or not genparams.get('using_openai_tools', False):
        return []
    tools = genparams.get('tools', [])
    if not tools:
        return []
    try:
        kwargs = dict(cached_jinja_kwargs or {})
        user_kwargs = genparams.get("chat_template_kwargs")
        if isinstance(user_kwargs, dict):
            kwargs.update(user_kwargs)
        if "reasoning_effort" in genparams and genparams["reasoning_effort"] is not None:
            kwargs["reasoning_effort"] = genparams["reasoning_effort"]

        tool_choice = genparams.get("tool_choice", "auto")
        if isinstance(tool_choice, dict):
            tool_choice = "required"
        elif tool_choice is None:
            tool_choice = "auto"
        else:
            tool_choice = str(tool_choice)

        raw = handle.parse_chat_tool_calls(
            text.encode("UTF-8"),
            json.dumps(tools).encode("UTF-8"),
            (cached_chat_template or "").encode("UTF-8"),
            json.dumps(kwargs).encode("UTF-8"),
            tool_choice.encode("UTF-8"),
            True,
            False)
        if not raw:
            return []
        parsed = json.loads(ctypes.string_at(raw).decode("UTF-8", "ignore"))
        if not isinstance(parsed, list):
            return []
        parsed = [normalize_tool_call_resp(obj) for obj in parsed if isinstance(obj, dict)]
        return coerce_tool_argtypes(parsed, tools)
    except Exception:
        return []

def extract_toolcall_prose_prefix_content(text: str):
    """Keep only the prose before the first recognized tool-call marker."""
    if not text:
        return None
    boundary = len(text)
    for start, _, required_match_txt, _ in tool_call_pairs:
        if required_match_txt and cached_chat_template and required_match_txt not in cached_chat_template:
            continue
        index = text.find(start)
        if index != -1:
            boundary = min(boundary, index)
    return (text[:boundary].strip() or None) if boundary < len(text) else None


def repack_toolcall_tags(text: str, original_tools:list):
    global thinkformats, tool_call_pairs
    tool_calls = []
    if not text:
        return tool_calls
    for fmt in thinkformats:
        pattern = f"{re.escape(fmt['start'])}.*?{re.escape(fmt['end'])}"
        text = re.sub(pattern, '', text, flags=re.DOTALL)
    text = text.strip()
    found = False
    for start, end, required_match_txt, streamhandled in tool_call_pairs:
        if required_match_txt and cached_chat_template and required_match_txt not in cached_chat_template:
            continue
        pattern=""
        if end:
            pattern = re.escape(start) + r"(.*?)" + re.escape(end)
        else:
            pattern = re.escape(start) + r"(.*)$"  # match to end of string
        matches = re.findall(pattern, text, flags=re.DOTALL)
        if matches:
            found = True
            for match in matches:
                normalizedtc = toolcall_to_normalized_json(match.strip(),start,end,required_match_txt)
                sub_tool_calls = extract_json_from_string(normalizedtc)
                tool_calls.extend(sub_tool_calls)
            break
    # fallback ONLY if no tags were found at all
    if not found:
        tool_calls = extract_json_from_string(text,True)
    tool_calls = coerce_tool_argtypes(tool_calls, original_tools)
    return tool_calls

def format_jinja(messages_orig, tools, chat_template_kwargs=None):
    try:
        def strftime_now(format='%Y-%m-%d %H:%M:%S'):
            return datetime.now().strftime(format)
        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        def raise_exception(msg):
            print(f"Warning: Jinja template raised an exception: {msg}")
            return ""
        global cached_chat_template
        from jinja2.ext import Extension, loopcontrols
        class IgnoreGenerationTags(Extension):
            tags = {"generation"}
            def parse(self, parser):
                parser.stream.skip(1)
                return parser.parse_statements( ("name:endgeneration",), drop_needle=True)
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        jinja_env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,  extensions=[IgnoreGenerationTags,loopcontrols])
        # sanitize messages to remove none types
        messages = json.loads(json.dumps(messages_orig))
        for m in messages:
            if m.get("content") is None:
                m["content"] = ""
            # strip mcp image b64 from tool string content so it isn't rendered as text (image is swept out separately)
            elif m.get("role", "") == "tool" and isinstance(m.get("content"), str):
                m["content"] = strip_mcpcontent_of_media(m["content"])
        # fix image placeholders, erase them and slap a reference onto the turn text message
        mediacount = 1
        for m in messages:
            if isinstance(m.get("content"), list):
                normalized = []
                turn_text = ""
                for item in m["content"]:
                    if item.get("type")=="text":
                        turn_text += item.get("text","")
                    elif item.get("type")=="image_url" or item.get("type")=="image":
                        turn_text += f"\n(Attached Image {mediacount})\n"
                        mediacount += 1
                    elif item.get("type")=="input_audio":
                        turn_text += f"\n(Attached Audio {mediacount})\n"
                        mediacount += 1
                    else:
                        normalized.append(item)
                if turn_text:
                    normalized.append({"type": "text","text": turn_text})
                m["content"] = normalized
        for m in messages: # Fix tool_calls arguments and content if parsable
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    func = tc.get("function", {})
                    args = func.get("arguments")
                    if isinstance(args, str):
                        try:
                            func["arguments"] = json.loads(args)
                        except Exception:
                            pass
        jinja_env.globals['strftime_now'] = strftime_now
        jinja_env.globals['raise_exception'] = raise_exception
        jinja_env.filters["tojson"] = tojson
        jinja_compiled_template = jinja_env.from_string(cached_chat_template)
        text = None
        messages_for_render = []
        assist_should_prefill = False
        chat_template_kwargs = chat_template_kwargs or {}
        last_assist_msg = ""
        if messages:
            last_assist_msg = messages[-1]["content"]
            assist_should_prefill = (messages and messages[-1]["role"].lower() == "assistant" and last_assist_msg and isinstance(last_assist_msg, str) and len(last_assist_msg.strip())>0) #avoid single character newline or space content
            last_assist_msg = "" if not assist_should_prefill else last_assist_msg
            messages_for_render = messages[:-1] if len(messages) > 1 and assist_should_prefill else messages
        if tools and len(tools)>0:
            text = jinja_compiled_template.render(messages=messages_for_render, tools=tools, add_generation_prompt=True, bos_token="", eos_token="", **chat_template_kwargs)
        else:
            text = jinja_compiled_template.render(messages=messages_for_render, add_generation_prompt=True, bos_token="", eos_token="", **chat_template_kwargs)
        if assist_should_prefill and text and last_assist_msg: # handle prefill continuations
            text = text + last_assist_msg
        return text if text else None
    except Exception as e:
        print(f"Jinja formatting failed: {e}")
        return None

def remove_outer_tags(inputstr):
    try:
        stripped = inputstr.strip()
        match = re.match(r'^<([^\s<>]+)>(.*?)</\1>\s*$', stripped, re.DOTALL) # Try angle brackets first
        if match:
            return match.group(2).strip()
        match = re.match(r'^\[([^\s<>]+)\](.*?)\[/\1]\s*$', stripped, re.DOTALL) # Then try square brackets
        if match:
            return match.group(2).strip()
        return stripped # If no match, return original string
    except Exception:
        return stripped

def normalize_anthropic_tools_input(tools): #Convert Anthropic-format tool definitions to OpenAI format.
    normalized = []
    for tool in tools:
        if not isinstance(tool, dict):
            print(f"Dropped unsupported tool: {tool}")
            continue
        if tool.get("type") == "function" and "function" in tool: # Already in OpenAI format — leave it alone
            normalized.append(tool)
            continue
        if "name" in tool and ("input_schema" in tool or "parameters" in tool):  # Anthropic format: top-level name + input_schema
            params = tool.get("input_schema", tool.get("parameters", {}))
            normalized.append({
                "type": "function",
                "function": {"name": tool["name"], "description": tool.get("description", ""), "parameters": params}
            })
            continue
        # Unknown format, drop the tool
        print(f"Dropped unsupported tool: {tool}")
        # normalized.append(tool)
    return normalized

def normalize_openai_tools_input(tools):
    """Keep only function tools that KoboldCpp can execute."""
    normalized = []
    if not isinstance(tools, list):
        print(f"Dropped unsupported tools value: {tools}")
        return normalized
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(tool, dict) and tool.get("type") == "function" and isinstance(function, dict) and function.get("name"):
            normalized.append(tool)
        else:
            # OpenAI built-in tools (for example web_search) require provider-side
            # implementations and cannot be exposed to the local model as functions.
            print(f"Dropped unsupported tool: {tool}")
    return normalized

def normalize_responses_tools_input(tools):
    """Convert Responses API function tools to Chat Completions format internally."""
    normalized = []
    if not isinstance(tools, list):
        print(f"Dropped unsupported tools value: {tools}")
        return normalized
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            print(f"Dropped unsupported tool: {tool}")
            continue
        if isinstance(tool.get("function"), dict):
            normalized.append(tool)  # tolerate the old, non-standard workaround
            continue
        if not tool.get("name"):
            print(f"Dropped unsupported tool: {tool}")
            continue
        function = {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
        }
        if "strict" in tool:
            function["strict"] = tool["strict"]
        normalized.append({"type": "function", "function": function})
    return normalized

def convert_responses_input_items(raw_input):
    """Convert Responses input items to the Chat Completions messages used internally."""
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}]
    if not isinstance(raw_input, list):
        return []

    def convert_content(content):
        if not isinstance(content, list):
            return content
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in ("input_text", "output_text", "text"):
                parts.append({"type": "text", "text": part.get("text", "")})
            elif part_type == "input_image":
                img = part.get("image_url", part.get("source", {}))
                parts.append({"type": "image_url", "image_url": {"url": img}})
        if all(part.get("type") == "text" for part in parts):
            return "".join(part.get("text", "") for part in parts)
        return parts

    converted = []
    for item in raw_input:
        if isinstance(item, str):
            converted.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue
        item_type = item.get("type", "message")
        if item_type == "function_call":
            call_id = item.get("call_id", item.get("id", ""))
            tool_call = {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            }
            if converted and converted[-1].get("role") == "assistant" and converted[-1].get("tool_calls"):
                converted[-1]["tool_calls"].append(tool_call)
            else:
                converted.append({"role": "assistant", "content": None, "tool_calls": [tool_call]})
        elif item_type == "function_call_output":
            converted.append({
                "role": "tool",
                "tool_call_id": item.get("call_id", ""),
                "content": convert_content(item.get("output", "")),
            })
        elif item_type == "message":
            converted.append({
                "role": item.get("role", "user"),
                "content": convert_content(item.get("content", "")),
            })
    return converted

def filter_tools_for_tool_choice(tools, tool_choice):
    """Return the tools exposed to the model after applying an explicit tool choice."""
    choice_type = ""
    requested_name = None
    if isinstance(tool_choice, str):
        choice_type = tool_choice.lower()
    elif isinstance(tool_choice, dict):
        choice_type = str(tool_choice.get("type", "")).lower()
        function = tool_choice.get("function")
        if choice_type == "function" and isinstance(function, dict):
            requested_name = function.get("name")
        elif choice_type in ("function", "tool"):
            # OpenAI Responses uses {"type":"function","name":"..."}; Anthropic uses
            # {"type":"tool","name":"..."}.
            requested_name = tool_choice.get("name")

    if choice_type == "none":
        return [], None, True
    if not isinstance(requested_name, str) or not requested_name:
        return tools, None, False

    requested_name_folded = requested_name.casefold()
    matching_tools = []
    canonical_name = requested_name
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if isinstance(name, str) and name.casefold() == requested_name_folded:
            matching_tools.append(tool)
            if len(matching_tools) == 1:
                canonical_name = name
    return matching_tools, canonical_name, False

def normalize_tool_call_resp(obj): # Normalize various tool call formats to OpenAI format
    if "type" in obj and "function" in obj: # Already in OpenAI format
        return obj
    if "name" in obj and ("arguments" in obj or "parameters" in obj):
        args = obj.get("arguments", obj.get("parameters", {}))
        return {
            "type": "function",
            "function": {
                "name": obj["name"],
                "arguments": args
            }
        }
    if "function" in obj and isinstance(obj["function"], dict):
        func = obj["function"]
        if "name" in func:
            return {
                "type": "function",
                "function": {
                    "name": func["name"],
                    "arguments": func.get("arguments", func.get("parameters", {}))
                }
            }

    return obj

def convert_tool_calls_to_ollama(tool_calls):
    ollama_tool_calls = []
    for idx, tool_call in enumerate(tool_calls or []):
        try:
            func = tool_call.get("function", {})
            args = func.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            ollama_tool_calls.append({
                "type": "function",
                "function": {
                    "index": idx,
                    "name": func.get("name", ""),
                    "arguments": args
                }
            })
        except Exception:
            pass
    return ollama_tool_calls

# Used to parse json for openai tool calls
def extract_json_from_string(input_string, check_strict=False):
    parsed_json = None
    input_string = remove_outer_tags(input_string) #if we detected wrapper tags, remove them

    try: # First check if model exported perfect json
        parsed_json = json.loads(input_string)
        if not isinstance(parsed_json, list):
            parsed_json = [parsed_json]
        return parsed_json
    except Exception:
        pass
    try: # Next check if all we need is to add brackets to make it perfect json
        parsed_json = json.loads(f"[{input_string}]")
        return parsed_json
    except Exception:
        pass
    try:
        if not check_strict: #only allow when not strict mode
            # Now use regular expression to match JSON objects or arrays in case part is valid json and part is not
            json_pattern = r'(\{.*?\}|\[.*?\])'  # was json_pattern = r'(\{.*\}|\[.*\])'
            potential_jsons = re.findall(json_pattern, input_string, re.DOTALL)
            for potential_json in potential_jsons:
                try:
                    parsed_json = json.loads(potential_json, strict=False)
                    if not isinstance(parsed_json, list):
                        parsed_json = [parsed_json]
                    return parsed_json
                except Exception:
                    continue
    except Exception:
        pass
    return []

def parse_last_logprobs(lastlogprobs):
    if not lastlogprobs:
        return None
    logprobsdict = {}
    logprobsdict['content'] = []
    logprobsdict['tokens'] = []
    logprobsdict['token_ids'] = []
    logprobsdict['token_logprobs'] = []
    logprobsdict['top_logprobs'] = []
    logprobsdict['text_offset'] = []
    text_offset_counter = 0
    for i in range(lastlogprobs.count):
        lp_content_item = {}
        logprob_item = lastlogprobs.logprob_items[i]
        toptoken = ctypes.string_at(logprob_item.selected_token).decode("UTF-8","ignore")
        logprobsdict['tokens'].append(toptoken)
        logprobsdict['token_ids'].append(logprob_item.selected_token_id)
        lp_content_item['token'] = toptoken
        lp_content_item['token_id'] = logprob_item.selected_token_id
        logprobsdict['token_logprobs'].append(logprob_item.selected_logprob)
        lp_content_item['logprob'] = logprob_item.selected_logprob
        lp_content_item['bytes'] = list(toptoken.encode('utf-8'))
        lp_content_item['top_logprobs'] = []
        logprobsdict['text_offset'].append(text_offset_counter)
        text_offset_counter += len(toptoken)
        tops = {}
        for j in range(min(logprob_item.option_count,logprobs_max)):
            tl_item = {}
            tl_item['logprob'] = logprob_item.logprobs[j]
            tokstr = ctypes.string_at(logprob_item.tokens[j]).decode("UTF-8","ignore")
            tops[tokstr] = logprob_item.logprobs[j]
            tl_item['token'] = tokstr
            tl_item['token_id'] = logprob_item.token_ids[j]
            tl_item['bytes'] = list(tokstr.encode('utf-8'))
            lp_content_item['top_logprobs'].append(tl_item)
        logprobsdict['top_logprobs'].append(tops)
        logprobsdict['content'].append(lp_content_item)
    return logprobsdict

def extract_tool_info_from_tool_array(chosen_tool, tools_array):
    found_function = ""
    found_tooljson = None
    try:
        if isinstance(chosen_tool, str):
            found_function = chosen_tool
        elif isinstance(chosen_tool, dict): #if we can match the tool name, we must use that tool, remove all other tools
            function = chosen_tool.get('function')
            found_function = function.get('name') if isinstance(function, dict) else chosen_tool.get('name', '')
        #if we find the function in tools, remove all other tools except the one matching the function name
        for tool in tools_array:
            if found_function and tool.get('type') == "function" and tool.get('function').get('name').lower() == found_function.lower():
                found_tooljson = tool
                break
    except Exception:
        # In case of any issues, just revert back to no specified function
        print("Tools parsing not valid - discarded")
        pass
    return found_tooljson

def extract_all_names_from_tool_array(tools_array):
    toolnames = []
    for tool in tools_array:
        try:
            if tool.get('type') == "function" and tool.get('function').get('name'):
                toolnames.append(tool.get('function').get('name'))
        except Exception:
            pass
    return toolnames

def strip_oaicontent_of_media(oaicontent):
    if isinstance(oaicontent, list):
        outarr = []
        for x in oaicontent:
            if not isinstance(x, dict):
                outarr.append({"type": "unknown", "data": "(base64 data attached)"})
                continue
            xtype = x.get("type","data")
            if xtype=="text":
                outarr.append(x)
            else:
                outarr.append({"type":xtype, "data":"(base64 data attached)"})
        return outarr
    return oaicontent

def get_base64_from_media_data(data):
    if isinstance(data, str) and data.startswith("data:") and "," in data:
        return data.split(",", 1)[1]
    return data

def sweep_media_from_mcpcontent(mcpcontentstr):
    images = []
    try:
        if isinstance(mcpcontentstr, str):
            mcp_pl = json.loads(mcpcontentstr)
            if isinstance(mcp_pl, dict) and isinstance(mcp_pl.get("content",None),list):
                for item in mcp_pl.get("content",[]):
                    if not isinstance(item, dict):
                        continue
                    if item.get("type","")=="image":
                        data = get_base64_from_media_data(item.get("data",""))
                        if data:
                            images.append(data)
    except Exception:
        pass
    return images

def strip_mcpcontent_of_media(mcpcontentstr):
    try:
        if isinstance(mcpcontentstr, str):
            #we try to strip out the b64 of MCP type tool responses with images for past turns
            mcp_pl = json.loads(mcpcontentstr)
            pl_modified = False
            if isinstance(mcp_pl, dict) and isinstance(mcp_pl.get("content",None),list):
                pl_arr = mcp_pl.get("content",[])
                for idx in range(len(pl_arr)):
                    if isinstance(pl_arr[idx], dict) and pl_arr[idx].get("type","")=="image" and pl_arr[idx].get("data","")!="":
                        pl_arr[idx]["data"] = "(base64 data attached)"
                        pl_modified = True
                if pl_modified:
                    mcpcontentstr = json.dumps(mcp_pl)
    except Exception:
        pass
    return mcpcontentstr

#returns the found JSON of the correct tool to use, or None if no tool is suitable
def determine_tool_json_to_use(genparams, curr_ctx, assistant_message_start, is_followup_tool):
    # tools handling: Check if user is passing a openai tools array, if so add to end of prompt before assistant prompt unless tool_choice has been set to None
    tools_array = genparams.get('tools', [])
    chosen_tool = genparams.get('tool_choice', "auto")
    messages = genparams.get('messages',[])
    toolmem = genparams.get("memory","")

    # first handle auto mode, determine whether a tool is needed
    used_tool_json = None
    if not curr_ctx:
        return None

    # get user's last message and last tool call results
    last_user_message = ""
    tool_call_results = ""

    images_added = [] #sometimes images are needed to make a decision too
    audio_added = []

    if messages:
        images_added, audio_added = sweep_media_from_messages(messages)
        reversed_messages = list(reversed(messages))
        for message in reversed_messages:
            if message["role"] == "user":
                last_user_message = message["content"]
                last_user_message = strip_oaicontent_of_media(last_user_message)
                last_user_message = f"\n\nUser's current request: {last_user_message}"
                break
        tool_call_chunk = []
        for message in reversed_messages:
            if message["role"] == "tool":
                toolrespstr = message["content"]
                if isinstance(toolrespstr, str):
                    toolrespstr = strip_mcpcontent_of_media(toolrespstr)
                else:
                    toolrespstr = strip_oaicontent_of_media(toolrespstr)
                tool_call_chunk.append(toolrespstr)
            else:
                break
        tmp_tool_replies = list(reversed(tool_call_chunk))
        if tmp_tool_replies and len(tmp_tool_replies)>0:
            tool_call_results = f"\n\nTool call responses: {tmp_tool_replies}"

    if tools_array and len(tools_array) > 0 and chosen_tool is not None and chosen_tool!="none":
        should_use_tools = True
        if chosen_tool=="auto" or chosen_tool=="required":
            # note: message string already contains the instruct start tag!
            temptoolnames = extract_all_names_from_tool_array(tools_array)
            tempjson = {}
            if chosen_tool=="required":
                custom_tools_prompt_json_format = "Respond with a JSON object using this structure:\r\n{\r\n    \"tool_name\": \"exact_tool_name_here\"\r\n}\r\n\r\nRules:\r\n- You must pick one of the tools to use, pick the most suitable tool."
                tempjson = {"type":"object","properties":{"tool_name":{"type":"string","enum":temptoolnames}},"required":["tool_name"],"additionalProperties":False}
            else:
                temptoolnames.append("null")
                custom_tools_prompt_json_format = "Respond with a JSON object using this structure:\r\n{\r\n    \"reasoning\": \"Your reasoning here\",\r\n    \"final_decision\": \"yes\" or \"no\",\r\n    \"tool_name\": \"exact_tool_name_here\" or \"null\"\r\n}\r\n\r\nRules:\r\n- Output only the JSON object. Do NOT add anything before or after the json object.\r\n- final_decision must be exactly \"yes\" or \"no\"\r\n- tool_name must be either an exact tool name, or if no tool is required, an empty string: \"\"\r\n- Keep reasoning short, maximum one or two sentences.\r\n- No unnecessary comments"
                tempjson = {"type":"object","properties":{"reasoning":{"type":"string"},"final_decision":{"type":"string","enum":["yes","no","Yes","No","YES","NO"," yes"," no"," Yes"," No"," YES"," NO"]},"tool_name":{"type":"string","enum":temptoolnames}},"required":["reasoning","final_decision","tool_name"],"additionalProperties":False}
            toolquerygrammar = convert_json_to_gbnf(tempjson)

            if not is_followup_tool:
                custom_tools_prompt = "Is calling one of the tools listed above absolutely essential to answer user's current request, or is a tool call optional?"
                custom_tools_prompt_processed = f"{curr_ctx}{last_user_message}\n\n{custom_tools_prompt} {custom_tools_prompt_json_format}{assistant_message_start}"
            else:
                custom_tools_prompt = "Given the tool call response to the user's current request, is another tool call needed to further answer user's message?"
                custom_tools_prompt_processed = f"{curr_ctx}{last_user_message}{tool_call_results}\n\n{custom_tools_prompt} {custom_tools_prompt_json_format}{assistant_message_start}"

            # first, prompt to see if a tool call is needed using the prompt above.
            # the result is a short explanation by the LLM on why a tool call is or is not needed, along with it's final decision at the end.
            temp_poll = {
                "prompt": custom_tools_prompt_processed,
                "memory": toolmem,
                "max_length":300,
                "temperature":0.1,
                "top_k":1,
                "rep_pen":1,
                "ban_eos_token":False,
                "grammar":toolquerygrammar
            }
            if len(images_added)>0:
                temp_poll["images"] = images_added
            if len(audio_added)>0:
                temp_poll["audio"] = audio_added
            temp_poll_result = generate(genparams=temp_poll)
            temp_poll_text = temp_poll_result['text'].strip().rstrip('.')
            temp_poll_data_arr = extract_json_from_string(temp_poll_text)
            temp_poll_data = temp_poll_data_arr[0] if (temp_poll_data_arr and len(temp_poll_data_arr)>0) else None

            if temp_poll_data:
                if chosen_tool!="required" and ("yes" not in temp_poll_data.get("final_decision","").lower() or "null" in temp_poll_data.get("tool_name","").lower()):
                    should_use_tools = False
                elif (chosen_tool=="auto" or chosen_tool=="required") and "null" not in temp_poll_data.get("tool_name","").lower():
                    chosen_tool = temp_poll_data.get("tool_name","").lower().strip()

            if not args.quiet:
                print(f"\n[TOOLCALL REASONING]: {temp_poll_text}")

        if should_use_tools:
            #first, try and extract a specific tool if selected
            used_tool_json = extract_tool_info_from_tool_array(chosen_tool, tools_array)
            if used_tool_json: #already found the tool we want, remove all others
                pass
            elif len(tools_array)==1:
                used_tool_json = tools_array[0]
            else: # we have to find the tool we want the old fashioned way
                toolnames = extract_all_names_from_tool_array(tools_array)
                if len(toolnames) == 1:
                    used_tool_json = extract_tool_info_from_tool_array(toolnames[0], tools_array)

    return used_tool_json

def compress_tools_array(tools_array):
    tools_array_filtered = []
    for tool_dict in tools_array:
        if not isinstance(tool_dict, dict):
            continue
        tool_data = tool_dict
        if 'function' in tool_dict:
            tool_data = tool_dict['function']
        if not isinstance(tool_data, dict) or not tool_data.get("name"):
            continue
        tool_props = {}
        params = tool_data.get("parameters", {})
        if not isinstance(params, dict):
            params = {}
        props = params.get("properties", {})
        if not isinstance(props, dict):
            props = {}
        for prop_name, prop_data in props.items():
            if not isinstance(prop_data, dict):
                continue
            prop_type = prop_data.get("type")
            if prop_type is None and "anyOf" in prop_data:
                for option in prop_data["anyOf"]:
                    if not isinstance(option, dict):
                        continue
                    option_type = option.get("type")
                    if option_type and option_type != "null":
                        prop_type = option_type
                        break
            if prop_type is None:
                prop_type = "string"
            tool_props[prop_name] = prop_type
        tools_array_filtered.append({
            "name": tool_data["name"],
            "description": tool_data.get("description", ""),
            "properties": tool_props
        })

    return tools_array_filtered

def sweep_media_from_messages(messages_array):
    images = []
    audio = []
    for message in messages_array:
        curr_content = message.get("content", None)
        if isinstance(curr_content, list):
            for item in curr_content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "image_url":
                    url = item.get("image_url", {}).get("url", "")
                    if url.startswith("data:image"):
                        images.append(url.split(",", 1)[1])
                elif item.get("type") == "image": #handle mcp image content blocks in a list
                    data = item.get("data", "")
                    if data:
                        images.append(get_base64_from_media_data(data))
                elif item.get("type") == "input_audio":
                    data = item.get("input_audio", {}).get("data")
                    if data:
                        audio.append(data)
        elif message.get("role", "")=="tool" and isinstance(curr_content, str): #handle mcp returned images
            images.extend(sweep_media_from_mcpcontent(curr_content))
        imgs_ollama = message.get("images", None)
        if imgs_ollama:
            for img in imgs_ollama:
                images.append(img)
    return images, audio


def apply_forced_sysprompt(genparams, api_format):
    forced_sysprompt = genparams.get("add_sysprompt", "")
    if not forced_sysprompt:
        return genparams
    if not isinstance(forced_sysprompt, str):
        forced_sysprompt = str(forced_sysprompt)

    # Responses and Anthropic requests are converted to OpenAI chat requests
    # below. Defer injection until that conversion so the prefix is not added
    # twice or lost when their messages array is rebuilt.
    if api_format == 8 or api_format == 9:
        return genparams

    if api_format == 4 or api_format == 7:
        messages = genparams.get("messages", [])
        if isinstance(messages, list):
            for message in messages:
                if not isinstance(message, dict) or message.get("role") != "system":
                    continue
                content = message.get("content", "")
                if isinstance(content, str):
                    message["content"] = forced_sysprompt + content
                elif isinstance(content, list):
                    content.insert(0, {"type": "text", "text": forced_sysprompt})
                else:
                    message["content"] = forced_sysprompt + ("" if content is None else str(content))
                break
            else:
                messages.insert(0, {"role": "system", "content": forced_sysprompt})
            genparams["messages"] = messages
            return genparams

    if api_format == 6:
        system_prompt = genparams.get("system", "")
        genparams["system"] = forced_sysprompt + (system_prompt if isinstance(system_prompt, str) else str(system_prompt))
    else:
        memory = genparams.get("memory", "")
        genparams["memory"] = forced_sysprompt + (memory if isinstance(memory, str) else str(memory))
    return genparams


def transform_genparams(genparams, api_format, use_jinja):
    global chatcompl_adapter, maxctx, thinkformats, cached_jinja_kwargs

    if api_format < 0: #not text gen, do nothing
        return

    jsongrammar = r"""
root   ::= arr
value  ::= object | array | string | number | ("true" | "false" | "null") ws
arr  ::=
  "[\n" ws (
            value
    (",\n" ws value)*
  )? "]"
object ::=
  "{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws
array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? "]" ws
string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4})
  )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [1-9] [0-9]{0,15})? ws
ws ::= | " " | "\n" [ \t]{0,20}
"""

    used_tool_json = None
    #api format 1=basic,2=kai,3=oai,4=oai-chat,5=interrogate,6=ollama,7=ollamachat,8=oai-responses,9=anthropic-messages
    apply_forced_sysprompt(genparams, api_format)
    #alias all nonstandard alternative names for rep pen.
    rp1 = float(genparams.get('repeat_penalty', 1.0))
    rp2 = float(genparams.get('repetition_penalty', 1.0))
    rp3 = float(genparams.get('rep_pen', 1.0))
    rp_max = max(rp1,rp2,rp3)
    genparams["rep_pen"] = rp_max
    if "use_default_badwordsids" in genparams and "ban_eos_token" not in genparams:
        genparams["ban_eos_token"] = genparams.get('use_default_badwordsids', False)

    if api_format==1:
        genparams["prompt"] = genparams.get('text', "")
        genparams["top_k"] = int(genparams.get('top_k', 100))
        genparams["max_length"] = int(genparams.get('max', args.defaultgenamt))

    elif api_format==2: #note: kobold api does not support tool calling
        adapter_obj = {} if chatcompl_adapter is None else chatcompl_adapter
        assistant_message_start = adapter_obj.get("assistant_start", "\n### Response:\n")
        assistant_message_gen = adapter_obj.get("assistant_gen", assistant_message_start)

    elif api_format==3 or api_format==4 or api_format==7:
        default_adapter = {} if chatcompl_adapter is None else chatcompl_adapter
        adapter_obj = genparams.get('adapter', default_adapter)
        default_max_tok = (genparams.get("max_length", args.defaultgenamt) if (api_format==4 or api_format==7) else args.defaultgenamt)
        oaiml = tryparseint(genparams.get('max_tokens', genparams.get('max_completion_tokens', default_max_tok)),default_max_tok)
        genparams["max_length"] = genparams.get('max_length', oaiml)
        if genparams["max_length"] <= 0:
            genparams["max_length"] = default_max_tok
        presence_penalty = genparams.get('presence_penalty', genparams.get('frequency_penalty', 0.0))
        genparams["presence_penalty"] = tryparsefloat(presence_penalty,0.0)
        # openai allows either a string or a list as a stop sequence
        if genparams.get('stop',[]) is not None:
            if isinstance(genparams.get('stop',[]), list):
                genparams["stop_sequence"] = genparams.get('stop', genparams.get('stop_sequence', []))
            else:
                genparams["stop_sequence"] = [genparams.get('stop')]

        genparams["sampler_seed"] = tryparseint(genparams.get('seed', -1),-1)
        genparams["mirostat"] = genparams.get('mirostat_mode', 0)

        if api_format==4 or api_format==7: #handle ollama chat here too
            if genparams.get("tools"):
                genparams["tools"] = normalize_openai_tools_input(genparams["tools"])
            effective_tools, named_tool_choice, tool_choice_none = filter_tools_for_tool_choice(
                genparams.get("tools", []), genparams.get("tool_choice", "auto"))
            genparams["tools"] = effective_tools
            genparams.pop('_tool_choice_function_name', None)
            if named_tool_choice:
                genparams['_tool_choice_function_name'] = named_tool_choice
            if tool_choice_none:
                # Do not expose or parse tools, and do not let a client-provided internal flag
                # turn tool handling back on. Historical tool messages still render normally.
                genparams["using_openai_tools"] = False
            # translate openai chat completion messages format into one big string.
            messages_array = genparams.get('messages', [])
            messages_string = adapter_obj.get("chat_start", "")
            system_message_start = adapter_obj.get("system_start", "\n### Instruction:\n")
            system_message_end = adapter_obj.get("system_end", "")
            user_message_start = adapter_obj.get("user_start", "\n### Instruction:\n")
            user_message_end = adapter_obj.get("user_end", "")
            assistant_message_start = adapter_obj.get("assistant_start", "\n### Response:\n")
            assistant_message_end = adapter_obj.get("assistant_end", "")
            assistant_message_gen = adapter_obj.get("assistant_gen", assistant_message_start)
            tools_message_start = adapter_obj.get("tools_start", "")
            tools_message_end = adapter_obj.get("tools_end", "")
            images_added = []
            audio_added = []
            continue_assistant_turn = genparams.get('continue_assistant_turn', True)
            latest_turn_was_assistant = False
            latest_turn_was_tool = False

            # handle structured outputs
            respformat = genparams.get('response_format', None)
            if respformat:
                try:
                    rt = respformat.get('type')
                    if rt.lower() == "json_schema":
                        schema = respformat.get('json_schema').get('schema')
                        decoded = convert_json_to_gbnf(schema)
                        if decoded:
                            genparams["grammar"] = decoded
                    elif rt.lower() == "json_object":
                        # the shared grammar is rooted at an array for tool calls; a json_object reply is one object
                        genparams["grammar"] = jsongrammar.replace("root   ::= arr", "root   ::= object", 1)
                except Exception:
                    # In case of any issues, just do normal gen
                    print("Structured Output not valid - discarded")
                    pass
            elif 'json_schema' in genparams:
                try:
                    schema = genparams.get('json_schema')
                    decoded = convert_json_to_gbnf(schema)
                    if decoded:
                        genparams["grammar"] = decoded
                except Exception:
                    print("Structured Output (old format) not valid - discarded")
                    pass

            message_index = 0
            attachedimgid = 0
            attachedaudid = 0
            jinja_output = None
            request_tools = genparams.get('tools', [])
            genparams['_jinja_tool_formatting_used'] = False
            genparams['_generic_tool_json_array_fix'] = False
            if use_jinja and cached_chat_template:
                copied_jinja_kwargs = dict(cached_jinja_kwargs or {})
                # Merge user-provided chat_template_kwargs into our defaults
                user_chat_template_kwargs = genparams.get("chat_template_kwargs")
                if user_chat_template_kwargs is not None and isinstance(user_chat_template_kwargs, dict):
                    # User kwargs override cached/default kwargs
                    copied_jinja_kwargs.update(user_chat_template_kwargs)
                if "reasoning_effort" in genparams and genparams["reasoning_effort"] is not None:
                    copied_jinja_kwargs["reasoning_effort"] = genparams["reasoning_effort"]
                if "enable_thinking" in copied_jinja_kwargs and not copied_jinja_kwargs["enable_thinking"]:
                    copied_jinja_kwargs["reasoning_strength"] = "none"
                elif "reasoning_effort" in copied_jinja_kwargs and copied_jinja_kwargs["reasoning_effort"]:
                    copied_jinja_kwargs["reasoning_strength"] = copied_jinja_kwargs["reasoning_effort"]
                jinja_output = format_jinja(messages_array,request_tools,copied_jinja_kwargs)
            if jinja_output:
                messages_string = jinja_output
                for pair in thinkformats:
                    starter = pair['start']
                    if jinja_output.rstrip().endswith(starter): #the prompt template already forced a start think.
                        genparams["already_started_thinking"] = True
                        break
                if request_tools and len(request_tools)>0:
                    genparams["using_openai_tools"] = True
                    genparams['_jinja_tool_formatting_used'] = True
                    if api_format == 4:
                        # Default Jinja tool requests to 0.5 and cap their temperature at tools_max_temperature.
                        genparams["temperature"] = min(tryparsefloat(genparams.get("temperature", 0.5), 0.5), tools_max_temperature)
                # handle media
                images_added, audio_added = sweep_media_from_messages(messages_array)
            else:
                if request_tools:
                    # inject the tools list at the top of the context window, even if context has shifted
                    # uses koboldcpp's special memory parameter
                    tools_string = f"{system_message_start}### Available Tools:\n{json.dumps(compress_tools_array(request_tools), indent=0)}{system_message_end}\n"
                    exist_mem = genparams.get('memory', "")
                    genparams["memory"] = tools_string + exist_mem

                for message in messages_array:
                    message_index += 1
                    latest_turn_was_assistant = False
                    latest_turn_was_tool = False
                    if message['role'] == "system":
                        messages_string += system_message_start
                    elif message['role'] == "user":
                        messages_string += user_message_start
                    elif message['role'] == "assistant":
                        messages_string += assistant_message_start
                        latest_turn_was_assistant = True
                    elif message['role'] == "tool":
                        latest_turn_was_tool = True
                        messages_string += tools_message_start
                        tcid = message.get("tool_call_id","")
                        tcid = ("" if not tcid else f" {tcid}")
                        messages_string += f"\nReceived results of function call{tcid}:\n"

                    # content can be a string or an array of objects
                    curr_content = message.get("content",None)
                    if api_format==7: #ollama handle vision
                        imgs = message.get("images",None)
                        if imgs and len(imgs) > 0:
                            for img in imgs:
                                images_added.append(img)
                    if not curr_content:
                        if "tool_calls" in message:
                            try:
                                nlstart = True
                                for tc in message.get("tool_calls"):
                                    if nlstart:
                                        nlstart = False
                                        messages_string += "\n"
                                    tcid = tc.get("id","")
                                    tcfnname = tc.get("function").get("name")
                                    tcfnargs = tc.get("function").get("arguments","")
                                    tcfnargs = (f" with arguments={tcfnargs}" if tcfnargs else "")
                                    messages_string += f"(Made a function call {tcid} to {tcfnname}{tcfnargs})\n"
                            except Exception:
                                messages_string += "\n(Made a function call)\n"
                        pass  # do nothing
                    elif isinstance(curr_content, str):
                        if latest_turn_was_tool:
                            images_added.extend(sweep_media_from_mcpcontent(curr_content))
                            curr_content = strip_mcpcontent_of_media(curr_content)
                        messages_string += curr_content
                    elif isinstance(curr_content, list): #is an array
                        for item in curr_content:
                            if isinstance(item, dict):
                                item_type = item.get("type", "")
                                if item_type=="text":
                                        messages_string += item['text']
                                elif item_type=="image_url":
                                    if 'image_url' in item and item['image_url'] and item['image_url']['url'] and item['image_url']['url'].startswith("data:image"):
                                        images_added.append(item['image_url']['url'].split(",", 1)[1])
                                        attachedimgid += 1
                                        messages_string += f"\n(Attached Image {attachedimgid})\n"
                                elif item_type=="image":
                                    data = get_base64_from_media_data(item.get("data", ""))
                                    if data:
                                        images_added.append(data)
                                        attachedimgid += 1
                                        messages_string += f"\n(Attached Image {attachedimgid})\n"
                                elif item_type=="input_audio":
                                    if 'input_audio' in item and item['input_audio'] and item['input_audio']['data']:
                                        audio_added.append(item['input_audio']['data'])
                                        attachedaudid += 1
                                        messages_string += f"\n(Attached Audio {attachedaudid})\n"
                            elif isinstance(item, str):
                                messages_string += item # If item is just a string, append it directly

                    # If last message, add any tools calls after message content and before message end token if any
                    if message_index == len(messages_array):
                        is_followup = (message['role'] == "tool")
                        #small hack: if the current turn is assistant, but its short (e.g. a prefilled name), and the previous turn was tool, consider it followup as well
                        if(not is_followup and message_index>1 and message['role'] == "assistant" and messages_array[message_index-2]['role']=="tool" and message['content'] and len(message['content']) < 100): #100 char limit
                            is_followup = True
                        used_tool_json = determine_tool_json_to_use(genparams, messages_string, assistant_message_start, is_followup)

                        if used_tool_json:
                            toolparamjson = None
                            toolname = None
                            # Set temperature lower automatically if function calling, cannot exceed 0.5
                            genparams["temperature"] = (tools_max_temperature if genparams.get("temperature", 0.5) > tools_max_temperature else genparams.get("temperature", 0.5))
                            genparams["using_openai_tools"] = True
                            genparams['_generic_tool_json_array_fix'] = True
                            # Set grammar to llamacpp example grammar to force json response (see https://github.com/ggerganov/llama.cpp/blob/master/grammars/json_arr.gbnf)
                            genparams["grammar"] = jsongrammar
                            try:
                                toolname = used_tool_json.get('function').get('name')
                                toolparamjson = used_tool_json.get('function').get('parameters')
                                bettergrammarjson = {"type":"array","items":{"type":"object","properties":{"id":{"type":"string","enum":["call_001"]},"type":{"type":"string","enum":["function"]},"function":{"type":"object","properties":{"name":{"type":"string"},"arguments":{}},"required":["name","arguments"],"additionalProperties":False}},"required":["id","type","function"],"additionalProperties":False}}
                                bettergrammarjson["items"]["properties"]["function"]["properties"]["arguments"] = toolparamjson
                                # Once the generic path selects a tool, require a call to that tool and honor the
                                # request's parallel call setting. A function without parameters takes an empty object.
                                bettergrammarjson["items"]["properties"]["function"]["properties"]["name"]["enum"] = [toolname]
                                bettergrammarjson["minItems"] = 1
                                if genparams.get("parallel_tool_calls", True) is False:
                                    bettergrammarjson["maxItems"] = 1
                                if toolparamjson is None:
                                    bettergrammarjson["items"]["properties"]["function"]["properties"]["arguments"] = {"type":"object","properties":{}}
                                decoded = convert_json_to_gbnf(bettergrammarjson)
                                if decoded:
                                    genparams["grammar"] = decoded
                            except Exception:
                                pass
                            tool_json_formatting_instruction = f"\nPlease use the provided schema to fill the parameters to create a function call for {toolname}, in the following format: " + json.dumps([{"id": "call_001", "type": "function", "function": {"name": f"{toolname}", "arguments": {"first property key": "first property value", "second property key": "second property value"}}}], indent=0)
                            messages_string += f"\n\nJSON Schema:\n{used_tool_json}\n\n{tool_json_formatting_instruction}{assistant_message_start}"

                    if message['role'] == "system":
                        messages_string += system_message_end
                    elif message['role'] == "user":
                        messages_string += user_message_end
                    elif message['role'] == "assistant":
                        messages_string += assistant_message_end
                    elif message['role'] == "tool":
                        messages_string += tools_message_end
                messages_string += assistant_message_gen
                if (latest_turn_was_assistant and continue_assistant_turn): #allow continue a prefill, chop off end
                    messages_string = messages_string[:-(len(assistant_message_gen)+len(assistant_message_end))]
            genparams["prompt"] = messages_string
            for pair in thinkformats:
                starter = pair['start']
                if messages_string.rstrip().endswith(starter): #the prompt template already forced a start think.
                    genparams["already_started_thinking"] = True
                    break
            if len(images_added)>0:
                genparams["images"] = images_added
            if len(audio_added)>0:
                genparams["audio"] = audio_added
            if len(genparams.get('stop_sequence', []))==0: #only set stop seq if it wont overwrite existing
                genparams["stop_sequence"] = [user_message_start.strip()]
            else:
                genparams["stop_sequence"].append(user_message_start.strip())
            if not used_tool_json and request_tools and latest_turn_was_tool:
                genparams["stop_sequence"].append("(Made a function call") # qol prevent fake toolcalls
            genparams["trim_stop"] = True


    elif api_format==5: #interrogation
        firstimg = genparams.get('image', "")
        image_url = firstimg if firstimg.startswith("data:image") else f"data:image/png;base64,{firstimg}"
        genparams["messages"] = [
            {
                "role": "system",
                "content": "You are a computer vision inspection tool. Answer from the supplied image (if any) only.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "In one to three sentences, write a descriptive caption for this image. Do not hallucinate results if no image is visible. If the image is missing or cannot be viewed, respond with 'Error: Image Vision Failed'.",
                    },
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]
        transform_genparams(genparams, 4, use_jinja)

    elif api_format==6:
        detokstr = ""
        tokids = genparams.get('context', [])
        adapter_obj = {} if chatcompl_adapter is None else chatcompl_adapter
        user_message_start = adapter_obj.get("user_start", "\n\n### Instruction:\n")
        assistant_message_start = adapter_obj.get("assistant_start", "\n\n### Response:\n")
        assistant_message_gen = adapter_obj.get("assistant_gen", assistant_message_start)
        try:
            detokstr = detokenize_ids(tokids,True)
        except Exception as e:
            utfprint("Ollama Context Error: " + str(e))
        ollamasysprompt = genparams.get('system', "")
        ollamabodyprompt = f"{detokstr}{user_message_start}{genparams.get('prompt', '')}{assistant_message_gen}"
        ollamaopts = genparams.get('options', {})
        if genparams.get('stop',[]) is not None:
            genparams["stop_sequence"] = genparams.get('stop', [])
        if "num_predict" in ollamaopts:
            genparams["max_length"] = ollamaopts.get('num_predict', args.defaultgenamt)
        if "num_ctx" in ollamaopts:
            genparams["max_context_length"] = ollamaopts.get('num_ctx', maxctx)
        if "temperature" in ollamaopts:
            genparams["temperature"] = ollamaopts.get('temperature', 0.7)
        if "top_k" in ollamaopts:
            genparams["top_k"] = ollamaopts.get('top_k', 100)
        if "top_p" in ollamaopts:
            genparams["top_p"] = ollamaopts.get('top_p', 0.9)
        if "seed" in ollamaopts:
            genparams["sampler_seed"] = tryparseint(ollamaopts.get('seed', -1),-1)
        if "stop" in ollamaopts:
            genparams["stop_sequence"] = ollamaopts.get('stop', [])
        genparams["stop_sequence"].append(user_message_start.strip())
        genparams["stop_sequence"].append(assistant_message_start.strip())
        genparams["trim_stop"] = True
        genparams["ollamasysprompt"] = ollamasysprompt
        genparams["ollamabodyprompt"] = ollamabodyprompt
        genparams["prompt"] = ollamasysprompt + ollamabodyprompt
    elif api_format==8: # OpenAI Responses API, oai-responses
        raw_input = genparams.get('input', '')
        raw_instructions = genparams.get('instructions', '')
        genparams['messages'] = convert_responses_input_items(raw_input)
        if raw_instructions and isinstance(raw_instructions, str):
            genparams['messages'].insert(0, {"role": "system", "content": raw_instructions})
        if "max_output_tokens" in genparams and "max_tokens" not in genparams:
            genparams["max_tokens"] = genparams["max_output_tokens"]
        if genparams.get("tools"):
            genparams["_responses_tools"] = copy.deepcopy(genparams["tools"])
            genparams["tools"] = normalize_responses_tools_input(genparams["tools"])
        transform_genparams(genparams, 4, use_jinja) # Delegate to the chat-completions transform by re-running as format 4
        return genparams
    elif api_format==9: # Anthropic Messages API
        genparams["max_length"] = genparams.get("max_tokens", args.defaultgenamt)
        if isinstance(genparams.get("stop_sequences"), list):
            genparams["stop"] = list(genparams["stop_sequences"])
        sys_prompt = genparams.get("system", "")
        messages = genparams.get("messages", [])
        if sys_prompt:
            if isinstance(sys_prompt, list): # Handle array-style system prompts
                sys_prompt = "".join([s.get("text","") for s in sys_prompt if s.get("type") == "text"])
            messages.insert(0, {"role": "system", "content": sys_prompt})
        # Normalize Anthropic multimodal content blocks to OAI-compatible format.
        # This is a two-pass process:
        #   Pass 1: For each message, normalize individual content block types (image/audio/document)
        #           and convert assistant tool_use blocks into OAI-style tool_calls.
        #   Pass 2: Expand user messages that contain tool_result blocks into separate role="tool"
        #           messages so the OAI chat path (format 4) can handle them correctly.

        def normalize_anthropic_content_block(item):
            """Convert a single Anthropic content block into its OAI-compatible equivalent(s).
            Returns a list of OAI content block dicts (usually one, but may be empty)."""
            item_type = item.get("type", "")
            if item_type == "text":
                return [item]  # already OAI-compatible
            elif item_type == "image":
                source = item.get("source", {})
                src_type = source.get("type", "")
                if src_type == "base64":
                    media_type = source.get("media_type", "image/jpeg")
                    data = source.get("data", "")
                    url = f"data:{media_type};base64,{data}"
                    return [{"type": "image_url", "image_url": {"url": url}}]
                elif src_type == "url":
                    url = source.get("url", "")
                    return [{"type": "image_url", "image_url": {"url": url}}]
                else:
                    return [{"type": "text", "text": "(Unsupported image source type)"}]
            elif item_type == "audio":
                source = item.get("source", {})
                src_type = source.get("type", "")
                if src_type == "base64":
                    media_type = source.get("media_type", "audio/wav")
                    data = source.get("data", "")
                    fmt = media_type.split("/")[-1] if "/" in media_type else media_type
                    return [{"type": "input_audio", "input_audio": {"data": data, "format": fmt}}]
                else:
                    return [{"type": "text", "text": "(Unsupported audio source type)"}]
            elif item_type == "document":
                source = item.get("source", {})
                doc_text = source.get("text", "") or source.get("data", "")
                if doc_text:
                    return [{"type": "text", "text": doc_text}]
                else:
                    return [{"type": "text", "text": "(Attached Unknown Document)"}]
            else:
                return [item]  # pass through unknown types (including tool_use, tool_result - handled below)

        def normalize_tool_result_content(tr_content):
            """Flatten the content of a tool_result block into an OAI-compatible content list.
            tr_content may be a plain string, a list of Anthropic content blocks, or None."""
            if tr_content is None:
                return []
            if isinstance(tr_content, str):
                return [{"type": "text", "text": tr_content}]
            if isinstance(tr_content, list):
                result = []
                for block in tr_content:
                    if isinstance(block, str):
                        result.append({"type": "text", "text": block})
                    elif isinstance(block, dict):
                        result.extend(normalize_anthropic_content_block(block))
                return result
            return [{"type": "text", "text": str(tr_content)}]

        # Pass 1: normalize content blocks per message; lift tool_use into tool_calls on assistant turns
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            role = msg.get("role", "")
            if role == "assistant":
                # Separate tool_use blocks from text/media blocks
                tool_calls = []
                normalized_content = []
                for item in content:
                    if item.get("type") == "tool_use":
                        # Convert Anthropic tool_use → OAI tool_calls entry
                        raw_input = item.get("input", {})
                        tool_calls.append({
                            "id": item.get("id", f"toolu_{id(item)}"),
                            "type": "function",
                            "function": {
                                "name": item.get("name", ""),
                                "arguments": json.dumps(raw_input) if isinstance(raw_input, dict) else str(raw_input)
                            }
                        })
                    else:
                        normalized_content.extend(normalize_anthropic_content_block(item))
                # Flatten normalized_content to a plain string if all text, else keep as list
                if all(b.get("type") == "text" for b in normalized_content):
                    msg["content"] = "".join(b.get("text", "") for b in normalized_content)
                else:
                    msg["content"] = normalized_content if normalized_content else None
                if tool_calls:
                    msg["tool_calls"] = tool_calls
            else:
                # For user/system/tool messages: normalize individual blocks but leave tool_result for pass 2
                normalized_content = []
                for item in content:
                    if item.get("type") == "tool_result":
                        normalized_content.append(item)  # handled in pass 2
                    else:
                        normalized_content.extend(normalize_anthropic_content_block(item))
                msg["content"] = normalized_content

        # Pass 2: expand user messages that carry tool_result blocks into separate role="tool" messages.
        # Anthropic puts tool_result blocks inside a user message; OAI expects them as role="tool" messages.
        expanded_messages = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content")
            if role == "user" and isinstance(content, list):
                tool_result_items = [item for item in content if isinstance(item, dict) and item.get("type") == "tool_result"]
                other_items = [item for item in content if not (isinstance(item, dict) and item.get("type") == "tool_result")]
                # Emit one role="tool" message per tool_result block
                for tr in tool_result_items:
                    tr_content_blocks = normalize_tool_result_content(tr.get("content"))
                    # Flatten to string if all-text for maximum compatibility with the OAI path
                    if all(b.get("type") == "text" for b in tr_content_blocks):
                        tr_content_str = "".join(b.get("text", "") for b in tr_content_blocks)
                    else:
                        tr_content_str = tr_content_blocks  # keep as list so image/audio blocks survive sweep_media
                    expanded_messages.append({
                        "role": "tool",
                        "tool_call_id": tr.get("tool_use_id", ""),
                        "content": tr_content_str
                    })
                # If any non-tool_result content remains, keep the user message
                if other_items:
                    # Flatten all-text content to string
                    if all(isinstance(b, dict) and b.get("type") == "text" for b in other_items):
                        msg["content"] = "".join(b.get("text", "") for b in other_items)
                    else:
                        msg["content"] = other_items
                    expanded_messages.append(msg)
                # If it was purely tool_result blocks, drop the now-empty user wrapper
            else:
                expanded_messages.append(msg)
        messages = expanded_messages
        genparams["messages"] = messages
        # Normalize Anthropic-format tool definitions to OpenAI format before delegating
        if genparams.get("tools"):
            genparams["tools"] = normalize_anthropic_tools_input(genparams["tools"])
        # Anthropic tool_choice is an object; map auto/any/none to the OpenAI strings. {"type":"tool","name":...} works as is.
        tool_choice = genparams.get("tool_choice")
        if isinstance(tool_choice, dict) and tool_choice.get("type") in ("auto", "any", "none"):
            genparams["tool_choice"] = {"auto": "auto", "any": "required", "none": "none"}[tool_choice["type"]]
        transform_genparams(genparams, 4, use_jinja) # Delegate to oai chat completions
        return genparams

    #final transformations (universal template replace)
    replace_instruct_placeholders = genparams.get('replace_instruct_placeholders', True)
    stop_sequence = (genparams.get('stop_sequence', []) if genparams.get('stop_sequence', []) is not None else [])
    stop_sequence = stop_sequence[:stop_token_max]
    if replace_instruct_placeholders:
        prompt = genparams.get('prompt', "")
        memory = genparams.get('memory', "")
        adapter_obj = {} if chatcompl_adapter is None else chatcompl_adapter
        system_message_start = adapter_obj.get("system_start", "\n### Instruction:\n")
        system_message_end = adapter_obj.get("system_end", "")
        user_message_start = adapter_obj.get("user_start", "\n### Instruction:\n")
        user_message_end = adapter_obj.get("user_end", "")
        assistant_message_start = adapter_obj.get("assistant_start", "\n### Response:\n")
        assistant_message_end = adapter_obj.get("assistant_end", "")
        assistant_message_gen = adapter_obj.get("assistant_gen", assistant_message_start)
        if isinstance(prompt, str): #needed because comfy SD uses same field name
            if assistant_message_gen and assistant_message_gen!=assistant_message_start: #replace final output tag with unspaced (gen) version if exists
                if "{{[OUTPUT]}}" in prompt:
                    prompt = replace_last_in_string(prompt,"{{[OUTPUT]}}",assistant_message_gen)
                elif "{{[OUTPUT]}}" in memory:
                    memory = replace_last_in_string(memory,"{{[OUTPUT]}}",assistant_message_gen)
                elif assistant_message_start and not assistant_message_gen.endswith(assistant_message_start) and prompt.rstrip().endswith(assistant_message_start):
                    prompt = replace_last_in_string(prompt, assistant_message_start, assistant_message_gen)
            if "{{[INPUT_END]}}" in prompt or "{{[OUTPUT_END]}}" in prompt:
                prompt = prompt.replace("{{[INPUT]}}", user_message_start)
                prompt = prompt.replace("{{[OUTPUT]}}", assistant_message_start)
                prompt = prompt.replace("{{[SYSTEM]}}", system_message_start)
                prompt = prompt.replace("{{[INPUT_END]}}", user_message_end)
                prompt = prompt.replace("{{[OUTPUT_END]}}", assistant_message_end)
                prompt = prompt.replace("{{[SYSTEM_END]}}", system_message_end)
                memory = memory.replace("{{[INPUT]}}", user_message_start)
                memory = memory.replace("{{[OUTPUT]}}", assistant_message_start)
                memory = memory.replace("{{[SYSTEM]}}", system_message_start)
                memory = memory.replace("{{[INPUT_END]}}", user_message_end)
                memory = memory.replace("{{[OUTPUT_END]}}", assistant_message_end)
                memory = memory.replace("{{[SYSTEM_END]}}", system_message_end)
            else:
                if "{{[INPUT]}}" in memory:
                    memory = memory.replace("{{[INPUT]}}", user_message_start, 1)
                else:
                    prompt = prompt.replace("{{[INPUT]}}", user_message_start, 1)
                prompt = prompt.replace("{{[INPUT]}}", assistant_message_end + user_message_start)
                prompt = prompt.replace("{{[OUTPUT]}}", user_message_end + assistant_message_start)
                prompt = prompt.replace("{{[SYSTEM]}}", system_message_start)
                prompt = prompt.replace("{{[INPUT_END]}}", "")
                prompt = prompt.replace("{{[OUTPUT_END]}}", "")
                prompt = prompt.replace("{{[SYSTEM_END]}}", "")
                memory = memory.replace("{{[INPUT]}}", assistant_message_end + user_message_start)
                memory = memory.replace("{{[OUTPUT]}}", user_message_end + assistant_message_start)
                memory = memory.replace("{{[SYSTEM]}}", system_message_start)
                memory = memory.replace("{{[INPUT_END]}}", "")
                memory = memory.replace("{{[OUTPUT_END]}}", "")
                memory = memory.replace("{{[SYSTEM_END]}}", "")
        for i in range(len(stop_sequence)):
            if stop_sequence[i] == "{{[INPUT]}}":
                stop_sequence[i] = user_message_start.strip()
            elif stop_sequence[i] == "{{[OUTPUT]}}":
                stop_sequence[i] = assistant_message_start.strip()
            elif stop_sequence[i] == "{{[INPUT_END]}}":
                stop_sequence[i] = (user_message_end.strip() if user_message_end.strip()!="" else "")
            elif stop_sequence[i] == "{{[OUTPUT_END]}}":
                stop_sequence[i] = (assistant_message_end.strip() if assistant_message_end.strip()!="" else "")
        stop_sequence = list(filter(None, stop_sequence))
        genparams["prompt"] = prompt
        genparams["memory"] = memory
    genparams["stop_sequence"] = stop_sequence
    return genparams

def LaunchWebbrowser(target_url, failedmsg):
    try:
        if os.name == "posix" and "DISPLAY" in os.environ:  # UNIX-like systems
            clean_env = os.environ.copy()
            clean_env.pop("LD_LIBRARY_PATH", None)
            clean_env["PATH"] = "/usr/bin:/bin"
            result = subprocess.run(["/usr/bin/env", "xdg-open", target_url], check=True, env=clean_env)
            if result.returncode == 0:
                return  # fallback successful
        raise RuntimeError("no xdg-open")
    except Exception:
        try:
            import webbrowser as wb
            if wb.open(target_url, autoraise=True):
                return  # If successful, exit the function
            raise RuntimeError("wb.open failed")
        except Exception:
            print(failedmsg)
            print(f"Please manually open your browser to {target_url}")

def get_my_epurl():
    global sslvalid
    httpsaffix = ("https" if sslvalid else "http")
    displayedport = (args.port if not args.proxy_port else args.proxy_port)
    endpoint_host = args.host
    if endpoint_host == "":
        endpoint_host = "localhost"
    elif endpoint_host == "0.0.0.0":
        endpoint_host = "127.0.0.1"
    elif endpoint_host in ("::", "[::]"):
        endpoint_host = "[::1]"
    elif ":" in endpoint_host and not endpoint_host.startswith("["):
        endpoint_host = f"[{endpoint_host}]"
    return f"{httpsaffix}://{endpoint_host}:{displayedport}"

proxy_reload_lock = threading.Lock()

def header_password_matches(headers, target_password, target_alt_password=None):
    if not target_password:
        return True
    auth_header = headers.get('Authorization', '')
    if not auth_header.startswith('Bearer '):
        return False
    token = auth_header[len('Bearer '):].strip()
    return token == target_password or bool(target_alt_password and token == target_alt_password)

###########################################################
###   A simple reverse proxy used in Kcpp Router mode   ###
###########################################################
class KcppProxyHandler(StreamWriteRetryMixin, http.server.BaseHTTPRequestHandler):
    sys_version = "1"
    server_version = "KoboldCppServer"
    protocol_version = "HTTP/1.1"
    HOP_BY_HOP = { "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade" }
    STREAM_CHUNK = 512

    def log_message(self, fmt, *args):
        global showdebug
        if showdebug:
            print(f"[proxy] {self.address_string()} {fmt % args}", flush=True)
        pass

    def wait_for_upstream_ready(self, port, timeout, interval):
        start = time.time()
        while time.time() - start < timeout:
            try:
                conn = http.client.HTTPConnection("localhost", port, timeout=5)
                conn.request("GET", "/api/v1/info/version")
                resp = conn.getresponse()
                if resp.status == 200:
                    data = resp.read()
                    try:
                        json.loads(data.decode("utf-8"))
                        return True
                    except Exception:
                        pass
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            time.sleep(interval)
        return False  # timeout

    def _handle(self):
        upstream_port = self.server.upstream_port
        length = self.headers.get("Content-Length") #  read request body
        body = None
        if length:
            body = self.rfile.read(int(length))
        headers = {} # forward headers
        for k, v in self.headers.items():
            if k.lower() not in self.HOP_BY_HOP:
                headers[k] = v
        headers["Connection"] = "close"

        global global_memory
        #specifically look for generation requests from completions or chat completions to handle hotswap
        is_post = self.command.upper() == "POST"
        clean_path = self.path.split("?")[0] #for cases where we do not want query params
        is_completions_path = (clean_path.endswith('/v1/completions') or clean_path.endswith('/v1/completion') or clean_path=='/completions')
        is_chat_completions_path = (clean_path.endswith('/v1/chat/completions') or clean_path=='/chat/completions')

        #any requests to the following endpoints is capable of waking the server
        wake_requests = ["/api/extra/generate/stream","/api/extra/tokencount","/api/v1/generate","/sdapi/v1/interrogate","/v1/completions","/v1/chat/completions","/v1/responses","/completions","/chat/completions","/responses","/api/extra/transcribe","/api/extra/music/transcribe","/v1/audio/transcriptions","/api/extra/tts","/v1/audio/speech","/api/extra/embeddings","/v1/embeddings","/api/embed","/api/extra/music/prepare","/api/extra/music/generate","/images/generations","/v1/images/generations","/images/edits","/v1/images/edits","/sdapi/v1/txt2img","/sdapi/v1/img2img","/sdapi/v1/upscale","/sdcpp/v1/img_gen","/api/generate", "/api/chat", "/v1/messages", "/messages"]
        is_wake_request = clean_path in wake_requests

        autoswapEnabled = global_memory["autoswapmode"] is not None and global_memory["autoswapmode"]
        model_switch_pass = False
        # The worker checks each route's access rules. Only authenticated requests may trigger a model reload here.
        can_reload = header_password_matches(self.headers, (args.password or "").strip(), args.adminpassword)

        with proxy_reload_lock:
            if can_reload and is_post and (is_completions_path or is_chat_completions_path or (not autoswapEnabled and is_wake_request)):
                model_name = ""
                if body:
                    try:
                        request_json = json.loads(body.decode("utf-8"))
                        model_name = request_json.get("model")
                    except Exception:
                        pass

                was_auto_unloaded = (global_memory["triggered_sleeping"] and global_memory["current_model"]=="unload_model")

                is_different_model = False
                # we only need to check if the currently loaded model is different from the requested model. everything else is handled downstream in the stack
                if model_name and model_name != global_memory["current_model"]:
                    is_different_model = True

                if is_different_model or was_auto_unloaded:
                    whitelist = get_current_admindir_list() # see if its an allowed swap
                    if was_auto_unloaded and not model_name:
                        model_name = "initial_model"
                    if model_name and model_name != global_memory["current_model"] and (model_name in whitelist):
                        model_switch_pass = True # only claim the request if we really are swapping
                        global_memory["last_active_timestamp"] = datetime.now()
                        global_memory["triggered_sleeping"] = False
                        reqbody = json.dumps({"filename":model_name})
                        reqheaders = {
                            'Content-Type': 'application/json',
                            'Content-Length': str(len(reqbody)),
                        }
                        if args.adminpassword:
                            reqheaders["Authorization"] = f"Bearer {args.adminpassword}"
                        conn = http.client.HTTPConnection('localhost', upstream_port, timeout=args.reqtimeout)
                        conn.request("POST", "/api/admin/reload_config", body=reqbody, headers=reqheaders)
                        resp = conn.getresponse()
                        time.sleep(3)
                        global_memory["last_active_timestamp"] = datetime.now()
                        global_memory["triggered_sleeping"] = False
                        if not self.wait_for_upstream_ready(upstream_port,args.reqtimeout,0.5):
                            self.send_error(504, "KoboldCpp model swap reload timed out")
                            return
                        time.sleep(0.1)
            if can_reload and autoswapEnabled and not model_switch_pass:
                textReqs = ["/api/extra/generate/stream","/api/extra/tokencount","/api/v1/generate","/sdapi/v1/interrogate","/v1/completions","/v1/chat/completions","/v1/responses","/completions","/chat/completions","/responses","/api/generate", "/api/chat", "/v1/messages", "/messages"]
                sttReqs = ["/api/extra/transcribe","/api/extra/music/transcribe","/v1/audio/transcriptions"]
                ttsReqs = ["/api/extra/tts", "/v1/audio/speech"]
                embedReqs = ["/api/extra/embeddings", "/v1/embeddings", "/api/embed"]
                musicReqs = ["/api/extra/music/prepare","/api/extra/music/generate"]
                imageReqs = ["/images/generations", "/v1/images/generations", "/images/edits", "/v1/images/edits", "/sdapi/v1/txt2img", "/sdapi/v1/img2img", "/sdapi/v1/upscale", "/sdcpp/v1/img_gen"] # "/sdapi/v1/sd-models", "/sdapi/v1/options", "/sdapi/v1/samplers"

                requestedType = None
                if any(clean_path.endswith(e) for e in textReqs):
                    requestedType = "text"
                elif any(clean_path.endswith(e) for e in sttReqs):
                    requestedType = "stt"
                elif any(clean_path.endswith(e) for e in ttsReqs):
                    requestedType = "tts"
                elif any(clean_path.endswith(e) for e in embedReqs):
                    requestedType = "embed"
                elif any(clean_path.endswith(e) for e in musicReqs):
                    requestedType = "music"
                elif any(clean_path.endswith(e) for e in imageReqs):
                    requestedType = "image"

                # A worker may contain several below-threshold model families. Only
                # restart when the requested family is neither resident nor the
                # family most recently requested for this configuration.
                loadedReqTypes = list(global_memory.get("loadedReqTypes", []))
                swapModeChanged = (requestedType is not None
                    and requestedType not in loadedReqTypes
                    and requestedType != global_memory["swapReqType"])
                if swapModeChanged:
                    global_memory["swapReqType"] = requestedType

                if (global_memory["swapReqType"] is not None and swapModeChanged):
                    global_memory["triggered_sleeping"] = False
                    reqbody = json.dumps({"filename":global_memory["current_model"], "baseconfig": global_memory["base_config"]})
                    reqheaders = {
                        'Content-Type': 'application/json',
                        'Content-Length': str(len(reqbody)),
                    }
                    if args.adminpassword:
                        reqheaders["Authorization"] = f"Bearer {args.adminpassword}"
                    conn = http.client.HTTPConnection('localhost', upstream_port, timeout=args.reqtimeout)
                    conn.request("POST", "/api/admin/reload_config", body=reqbody, headers=reqheaders)
                    resp = conn.getresponse()
                    time.sleep(3)
                    global_memory["last_active_timestamp"] = datetime.now()
                    if not self.wait_for_upstream_ready(upstream_port,args.reqtimeout,0.5):
                        self.send_error(504, "KoboldCpp model swap reload timed out")
                        return
                    time.sleep(0.1)

        try:  # connect upstream
            conn = http.client.HTTPConnection('localhost', upstream_port, timeout=args.reqtimeout)
            conn.request( self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
        except OSError as e:
            if args.debugmode:
                print(f"OSError has occurred: {e}")
            html_502 = """
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>502 - KoboldCpp</title>
                <style>
                *,dialog{padding:0;margin:0}*{box-sizing:border-box}body{background-color:#0a0e14;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Oxygen,Ubuntu,sans-serif;min-height:100vh;display:flex;justify-content:center;align-items:center}dialog{background-color:#1a222e;border:1px solid #3a4a5a;border-radius:4px;width:90%;max-width:550px;box-shadow:0 8px 32px rgba(0,0,0,.6);position:absolute;top:50%;left:50%;transform:translate(-50%,-50%)}dialog::backdrop{background-color:rgba(0,0,0,.7)}.dialog-header{background-color:#3a506b;padding:14px 18px;border-bottom:1px solid #2a3a4a}.dialog-header h2{color:#e8e8e8;font-size:15px;font-weight:600;margin:0}.dialog-content{padding:24px 20px;text-align:center}.dialog-content p{color:#d0d0d0;font-size:15px;line-height:1.7;margin:0 0 16px}.dialog-content p:last-child{margin-bottom:0;font-style:italic;color:#a0a0a0}
                </style>
            </head>
            <body>
                <dialog open>
                    <div class="dialog-header"><h2>KoboldCpp is not available.</h2></div>
                    <div class="dialog-content">
                        <p>It may take some time during a model (re)load before it is ready to use.</p>
                        <p>Taking a long time for this message to go away?<br>It may have crashed, check the logs.</p>
                        <p>Your browser should automatically refresh when KoboldCpp is back online.</p>
                    </div>
                </dialog>
            </body>
            <script>
                setInterval(async () => {
                    try {
                        const response = await fetch(window.location.href, { cache: "no-store" });
                        if (response.ok) {
                            window.location.reload();
                        }
                    } catch (err) {
                        // Ignore network errors and try again on next interval
                    }
                }, 2000);
            </script>
            </html>
            """
            self.send_response(502)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_502.encode("utf-8"))))
            self.end_headers()
            self._write_http_bytes(html_502.encode("utf-8"))
            return


        self.send_response(resp.status, resp.reason) # forward response headers
        for k, v in resp.getheaders():
            lk = k.lower()
            if lk in self.HOP_BY_HOP:
                continue
            self.send_header(k, v)
        self.end_headers()
        self.close_connection = True

        try:  # stream response
            while True:
                chunk = resp.read1(self.STREAM_CHUNK)
                if not chunk:
                    break
                if not self._write_http_bytes(chunk):
                    break
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
                conn.close()

    # proxy all HTTP methods
    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle
    do_DELETE = _handle
    do_PATCH = _handle
    do_OPTIONS = _handle
    do_HEAD = _handle

class KcppProxyHttpServer(http.server.HTTPServer):
    def __init__(self, server_address, RequestHandlerClass, upstream_port):
        self.upstream_port = upstream_port
        super().__init__(server_address, RequestHandlerClass)
    def process_request(self, request, client_address):
        thread = threading.Thread(target=self._worker,args=(request, client_address),daemon=True)
        thread.start()
    def _worker(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        finally:
            self.shutdown_request(request)

def create_server_ssl_context(ssl_config):
    if not ssl_config:
        return None
    import ssl
    try:
        if len(ssl_config) != 2 or not all(isinstance(path, str) for path in ssl_config):
            raise ValueError("Provide a certificate file and a key file.")
        context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        # Do not prompt for an encrypted key in a background server process.
        context.load_cert_chain(certfile=os.path.abspath(ssl_config[0]),
                                keyfile=os.path.abspath(ssl_config[1]), password=lambda: "")
        return context
    except (OSError, ValueError, TypeError) as exc:
        raise SystemExit(f"Your SSL configuration is INVALID: {exc}") from None


def run_router_proxy(proxy_port, upstream_port):
    server = KcppProxyHttpServer(("", proxy_port), KcppProxyHandler, upstream_port)
    global args, sslvalid
    if args.ssl and sslvalid:
        import ssl
        if args.nocertify:
            ssl._create_default_https_context = ssl._create_unverified_context
        context = create_server_ssl_context(args.ssl)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        print(f"KoboldCpp Proxy starting on port {proxy_port} (SSL/HTTPS), forwarding to port {upstream_port}",flush=True)
    else:
        print(f"KoboldCpp Proxy starting on port {proxy_port}, forwarding to port {upstream_port}",flush=True)
    proxy_thread = threading.Thread(target=server.serve_forever, daemon=True)
    proxy_thread.start()
    return server  # Return the server object in case you need to shut it down later


#################################################################
### A hacky simple HTTP server simulating a kobold api by Concedo
### we are intentionally NOT using flask, because we want MINIMAL dependencies
#################################################################
class KcppServerRequestHandler(StreamWriteRetryMixin, http.server.SimpleHTTPRequestHandler):
    sys_version = "1"
    server_version = "KoboldCppServer"

    def __init__(self, addr, port):
        self.addr = addr
        self.port = port

    def __call__(self, *args, **kwargs):
        # Each server worker reuses this handler across connections. A failed
        # header write leaves the previous response's buffer uncleared.
        self._headers_buffer = []
        self._stream_write_active = False
        super().__init__(*args, **kwargs)

    def log_message(self, format, *args):
        global showdebug
        if showdebug:
            super().log_message(format, *args)
        pass

    def extract_formdata_from_file_upload(self, body):
        result = {"file": None, "prompt": None, "language": None}
        try:
            if 'content-type' in self.headers and self.headers['content-type']:
                boundary = self.headers['content-type'].split("=")[1].encode()
                if boundary:
                    fparts = body.split(boundary)
                    for fpart in fparts:
                        detected_upload_filename = re.findall(r'Content-Disposition[^;]*;\s*name=(?:"file"|file)\s*;\s*filename=(?:"([^"]+)"|([^\s";]+))', fpart.decode('utf-8',errors='ignore'),flags=re.IGNORECASE)
                        detected_upload_filename_comfy = re.findall(r'Content-Disposition[^;]*;\s*name=(?:"image"|image)\s*;\s*filename=(?:"([^"]+)"|([^\s";]+))', fpart.decode('utf-8',errors='ignore'),flags=re.IGNORECASE)
                        if detected_upload_filename and len(detected_upload_filename)>0:
                            utfprint(f"Detected uploaded file: {detected_upload_filename[0]}")
                            file_content_start = fpart.find(b'\r\n\r\n') + 4  # Position after headers
                            file_content_end = fpart.rfind(b'\r\n')  # Ending boundary
                            if file_content_start != -1 and file_content_end != -1:
                                if "file" in result and result["file"] is None:
                                    file_data = fpart[file_content_start:file_content_end]
                                    file_data_base64 = base64.b64encode(file_data).decode('utf-8',"ignore")
                                    base64_string = f"data:audio/wav;base64,{file_data_base64}"
                                    result["file"] = base64_string
                        elif detected_upload_filename_comfy and len(detected_upload_filename_comfy)>0:
                            utfprint(f"Detected uploaded image: {detected_upload_filename_comfy[0]}")
                            file_content_start = fpart.find(b'\r\n\r\n') + 4  # Position after headers
                            file_content_end = fpart.rfind(b'\r\n')  # Ending boundary
                            if file_content_start != -1 and file_content_end != -1:
                                if "file" in result and result["file"] is None:
                                    file_data = fpart[file_content_start:file_content_end]
                                    file_data_base64 = base64.b64encode(file_data).decode('utf-8',"ignore")
                                    base64_string = f"{file_data_base64}"
                                    result["file"] = base64_string

                        # Check for fields
                        detected_prompt_field = re.findall(r'Content-Disposition.*name="prompt"\r\n\r\n(.*)\r\n', fpart.decode('utf-8', errors='ignore'))
                        if detected_prompt_field and len(detected_prompt_field)>0:
                            result["prompt"] = detected_prompt_field[0].strip()  # Extract and strip whitespace

                        detected_lang_field = re.findall(r'Content-Disposition.*name="language"\r\n\r\n(.*)\r\n', fpart.decode('utf-8', errors='ignore'))
                        if detected_lang_field and len(detected_lang_field)>0:
                            result["language"] = detected_lang_field[0].strip()  # Extract and strip whitespace

            if not ("file" in result and result["file"]):
                print("Uploaded file not found.")
            return result
        except Exception as e:
            print(f"File Upload Process Error: {e}")
            return result

    def extract_multipart_formdata(self, body):
        result = {"fields": {}, "files": {}}
        try:
            content_type = self.headers.get('content-type', '') or self.headers.get('Content-Type', '')
            boundary_match = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type, flags=re.IGNORECASE)
            if not boundary_match:
                return result
            boundary = (boundary_match.group(1) or boundary_match.group(2) or "").strip()
            if not boundary:
                return result
            delimiter = ("--" + boundary).encode()
            for part in body.split(delimiter):
                part = part.strip(b"\r\n")
                if not part or part == b"--":
                    continue
                if part.endswith(b"--"):
                    part = part[:-2].rstrip(b"\r\n")
                header_end = part.find(b"\r\n\r\n")
                if header_end < 0:
                    continue
                header_text = part[:header_end].decode("utf-8", errors="ignore")
                content = part[header_end + 4:]
                if content.endswith(b"\r\n"):
                    content = content[:-2]
                name_match = re.search(r'Content-Disposition[^;]*;.*\bname=(?:"([^"]+)"|([^;\s]+))', header_text, flags=re.IGNORECASE)
                if not name_match:
                    continue
                name = name_match.group(1) or name_match.group(2)
                filename_match = re.search(r'\bfilename=(?:"([^"]*)"|([^;\s]*))', header_text, flags=re.IGNORECASE)
                if filename_match:
                    file_data_base64 = base64.b64encode(content).decode("utf-8", "ignore")
                    result["files"].setdefault(name, []).append(file_data_base64)
                else:
                    result["fields"][name] = content.decode("utf-8", errors="ignore").strip()
            return result
        except Exception as e:
            print(f"Multipart FormData Process Error: {e}")
            return result

    def extract_oai_image_edit_formdata(self, body):
        formdata = self.extract_multipart_formdata(body)
        genparams = dict(formdata.get("fields", {}))
        files = formdata.get("files", {})
        images = []
        for key in ("image", "image[]"):
            images.extend(files.get(key, []))
        if images:
            genparams["image"] = images
        if files.get("mask"):
            genparams["mask"] = files["mask"][0]
        return genparams

    def prepare_basic_responses_body(self,resp_id,genparams):
        global friendlymodelname
        global autoswapmode, textName, sttName, ttsName, embedName, musicName, imageName, mmprojName

        modelNameToReturn = friendlymodelname
        if autoswapmode and textName is not None:
            modelNameToReturn = textName
        ret = {
            "id": resp_id,
            "object": "response",
            "created_at": int(time.time()),
            "completed_at": None,
            "incomplete_details": None,
            "previous_response_id": None,
            "truncation": "disabled",
            "parallel_tool_calls": False,
            "text": {"format": {"type": "text"},"verbosity": "medium"},
            "instructions": genparams.get('instructions', None),
            "model": modelNameToReturn,
            "error": None,
            "metadata": {},
            "tools": genparams.get('_responses_tools', genparams.get('tools', [])),
            "tool_choice": genparams.get("tool_choice", "auto"),
            "background": False,
            "service_tier": "default",
            "safety_identifier": None,
            "prompt_cache_key": None,
            "max_tool_calls": None,
            "store": False,
            "top_p": genparams.get("top_p", 0.9),
            "max_output_tokens":genparams.get("max_length", None),
            "presence_penalty": genparams.get("presence_penalty", 0),
            "frequency_penalty": genparams.get("frequency_penalty", 0),
            "top_logprobs": 0,
            "temperature": genparams.get("temperature", 1),
            "reasoning": {"effort": None, "summary": None},
            "usage": None
        }
        return ret

    def make_openai_generation_error(self):
        return {"error": {"message": "The model failed to generate a response.",
                          "type": "server_error", "param": None, "code": "server_error"}}

    async def generate_text(self, genparams, api_format, stream_flag):
        global friendlymodelname, chatcompl_adapter, currfinishreason, thinkformats
        global autoswapmode, textName, sttName, ttsName, embedName, musicName, imageName, mmprojName

        currfinishreason = None
        req_id_suffix = genparams.get('oai_uniqueid',1)
        chatcmpl_id = f"chatcmpl-A{req_id_suffix}"
        cmpl_id = f"cmpl-A{req_id_suffix}"
        is_background_worker = (
            genparams.get('genkey', '').startswith('HORDEREQ_') or
            self.headers.get('X-KoboldCpp-Background-Worker') == 'beavernet'
        )

        def run_blocking():  # api format 1=basic,2=kai,3=oai,4=oai-chat
            # flag instance as non-idle for a while
            if not is_background_worker:
                global last_non_horde_req_time
                last_non_horde_req_time = time.time()

            return generate(genparams=genparams,stream_flag=stream_flag)

        genout = {"text": "", "status": -1, "stopreason": -1, "prompt_tokens":0, "completion_tokens": 0, "total_tokens": 0}
        if api_format in (3, 4):
            genparams['_oai_generation_pending'] = True
        try:
            # Leave the event loop free to monitor non-streaming requests too.
            # asyncio.run waits for this executor before the request handler returns.
            loop = asyncio.get_running_loop()
            genout = await loop.run_in_executor(None, run_blocking)
        finally:
            genparams.pop('_oai_generation_pending', None)

        recvtxt = genout['text']
        if recvtxt is not None and not isinstance(recvtxt, str):
            recvtxt = recvtxt.decode("UTF-8", "ignore") if isinstance(recvtxt, bytes) else str(recvtxt)
        prompttokens = genout['prompt_tokens'] if genout['prompt_tokens'] > 0 else 0
        comptokens = genout['completion_tokens'] if genout['completion_tokens'] > 0 else 0
        if genout.get('status') == 1:
            effective_context = tryparseint(
                genparams.get('max_context_length', maxctx), maxctx
            )
            if maxctx > 0:
                effective_context = min(effective_context, maxctx)
            context_management.record_generation(self.headers, genout, effective_context)
        currfinishreason = "error" if (genout['stopreason'] == -2) else ("stop" if genout['stopreason'] in (1, 2) else "length")
        if api_format in (3, 4) and (genout['stopreason'] == -2 or genout['status'] == 0):
            genparams['_oai_generation_error'] = True
            return self.make_openai_generation_error()

        # grab logprobs if not streaming
        logprobsdict = None
        if not stream_flag and ("logprobs" in genparams and genparams["logprobs"]):
            lastlogprobs = handle.last_logprobs()
            logprobsdict = parse_last_logprobs(lastlogprobs)

        # flag instance as non-idle for a while
        if not is_background_worker:
            global last_non_horde_req_time
            last_non_horde_req_time = time.time()

        utfprint("\nOutput: " + recvtxt,1)

        # The native parser needs the full output to match reasoning in the generation prompt.
        native_toolcall_text = recvtxt
        #handle potential think tags, but only chat completions will return them. the others just drop them
        reasoningtxt = ""
        if api_format==4 or api_format==8 or api_format==9: #chat completions, responses and anthropic messages, but only chat has reasoning returned
            if recvtxt:
                for pair in thinkformats:
                    starter = pair['start']
                    ender = pair['end']
                    start_idx = recvtxt.find(starter)
                    end_idx = recvtxt.find(ender, start_idx + len(starter))
                    if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
                        reasoningtxt = recvtxt[start_idx + len(starter):end_idx]
                        recvtxt = recvtxt[:start_idx] + recvtxt[end_idx + len(ender):]
                        break
                    # A shared message terminator alone does not imply reasoning.
                    elif starter not in recvtxt and ender in recvtxt and (not pair.get('shared_end', False) or genparams.get('already_started_thinking', False)):
                        parts = recvtxt.split(ender, 1)
                        reasoningtxt = parts[0]
                        recvtxt = parts[1]
                        break

        #tool calls resolution
        tool_calls = []
        if api_format == 4 or api_format == 2 or api_format == 7 or api_format == 8 or api_format == 9:
            using_openai_tools = genparams.get('using_openai_tools', False)
            if using_openai_tools:
                # first, let llama.cpp's chat parser handle known template-specific tool formats
                tool_calls = native_parse_toolcall_tags(native_toolcall_text, genparams)
                # fallback: check and potentially segment multiple tags for multi-tool calls
                if not tool_calls:
                    tool_calls = repack_toolcall_tags(recvtxt,genparams.get('tools', []))
                if tool_calls and len(tool_calls)>0:
                    flat = []
                    for obj in tool_calls:
                        if isinstance(obj, list):
                            flat.extend(item for item in obj if isinstance(item, dict))
                        elif isinstance(obj, dict):
                            flat.append(obj)
                    tool_calls = [normalize_tool_call_resp(obj) for obj in flat]
                    tool_calls = [tc for tc in tool_calls if isinstance(tc, dict) and isinstance(tc.get("function", None), dict) and tc["function"].get("name")]
                named_tool_choice = genparams.get('_tool_choice_function_name')
                if tool_calls and named_tool_choice:
                    # The native parser knows the filtered tool list, but the permissive fallback can
                    # still recognize a model-emitted name that was not offered. Never surface it.
                    matching_tool_calls = []
                    for tc in tool_calls:
                        function = tc.get("function", {})
                        name = function.get("name")
                        if isinstance(name, str) and name.casefold() == named_tool_choice.casefold():
                            function["name"] = named_tool_choice
                            matching_tool_calls.append(tc)
                    tool_calls = matching_tool_calls
                if tool_calls and len(tool_calls)>0:
                    for tc in tool_calls:
                        tcarg = tc.get("function",{}).get("arguments",None)
                        tc["id"] = f"call_{random.randint(1000000, 9999999)}"
                        if tcarg is not None and not isinstance(tcarg, str):
                            tc["function"]["arguments"] = json.dumps(tcarg)
                    recvtxt = extract_toolcall_prose_prefix_content(recvtxt)
                    currfinishreason = "tool_calls"
                    utfprint(f"\nExecute Toolcall: {json.dumps(tool_calls)}",1)
        if recvtxt:
            recvtxt = strip_address_headers(recvtxt)

        modelNameToReturn = friendlymodelname
        if autoswapmode and textName is not None:
            modelNameToReturn = textName
        if api_format == 1:
            res = {"data": {"seqs": [recvtxt]}}
        elif api_format == 3:
            res = {"id": cmpl_id, "object": "text_completion", "created": int(time.time()), "model": modelNameToReturn,
                   "usage": {"prompt_tokens": prompttokens, "completion_tokens": comptokens, "total_tokens": (prompttokens+comptokens)},
                   "choices": [{"text": recvtxt, "index": 0, "finish_reason": currfinishreason, "logprobs":logprobsdict}]}
        elif api_format == 4: #chat completions
            ccmsg = {"role": "assistant", "content": recvtxt, "tool_calls": tool_calls}
            if reasoningtxt and genparams.get('encapsulate_thinking', True):
                ccmsg["reasoning_content"] = reasoningtxt
            else:
                ccmsg["content"] = reasoningtxt + (recvtxt if recvtxt else "")
            res = {"id": chatcmpl_id, "object": "chat.completion", "created": int(time.time()), "model": modelNameToReturn,
                   "usage": {"prompt_tokens": prompttokens, "completion_tokens": comptokens, "total_tokens": (prompttokens+comptokens)},
                   "choices": [{"index": 0, "message": ccmsg, "finish_reason": currfinishreason, "logprobs":logprobsdict}]}
        elif api_format == 5: # interrogation
            res = {"caption": end_trim_to_sentence(recvtxt)}
        elif api_format == 6:
            oldprompt = genparams.get('ollamabodyprompt', "")
            tokarr = tokenize_ids(oldprompt+recvtxt,False)
            res = {"model": modelNameToReturn,"created_at": str(datetime.now(timezone.utc).isoformat()),"response":recvtxt,"done": True,"done_reason":currfinishreason,"context": tokarr,"total_duration": 1,"load_duration": 1,"prompt_eval_count": prompttokens,"prompt_eval_duration": 1,"eval_count": comptokens,"eval_duration": 1}
        elif api_format == 7:
            ccmsg = {"role":"assistant","content":recvtxt or ""}
            ollama_tool_calls = convert_tool_calls_to_ollama(tool_calls)
            if ollama_tool_calls:
                ccmsg["tool_calls"] = ollama_tool_calls
            res = {"model": modelNameToReturn,"created_at": str(datetime.now(timezone.utc).isoformat()),"message":ccmsg,"done": True,"done_reason":currfinishreason,"total_duration": 1,"load_duration": 1,"prompt_eval_count": prompttokens,"prompt_eval_duration": 1,"eval_count": comptokens,"eval_duration": 1}
        elif api_format == 8: #oai-responses
            resp_id = f"resp-A{genparams.get('oai_uniqueid', 1)}"
            output_item_id = f"msg_0{genparams.get('oai_uniqueid', 1)}"
            output_items = []
            if recvtxt:    # Add text message if there's content
                output_items.append({
                    "type": "message",
                    "id": output_item_id,
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": recvtxt, "annotations": [], "logprobs": []}]
                })
            if tool_calls and len(tool_calls) > 0:  # Add function call items if tool calls exist
                for tc in tool_calls:
                    output_items.append({"type": "function_call", "id": tc.get("id", ""), "call_id": tc.get("id", ""), "name": tc.get("function", {}).get("name", ""), "arguments": tc.get("function", {}).get("arguments", "{}"), "status": "completed"})
            res = self.prepare_basic_responses_body(resp_id,genparams)
            res["completed_at"] = int(time.time())
            res["status"] = "completed" if currfinishreason != "error" else "failed"
            res["output"] = output_items
            res["usage"] = {"input_tokens": prompttokens, "output_tokens": comptokens, "total_tokens": prompttokens + comptokens, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}
        elif api_format == 9:  # Anthropic Format
            anthropic_stopseq = None
            if tool_calls and len(tool_calls) > 0:
                anthropic_reason = "tool_use"
                content_blocks = []
                if reasoningtxt and genparams.get('encapsulate_thinking', True):
                    content_blocks.append({"type": "thinking", "thinking": reasoningtxt})
                if recvtxt:  # include any text that preceded the tool call
                    content_blocks.append({"type": "text", "text": recvtxt})
                for tc in tool_calls:
                    func = tc.get("function", {})
                    raw_args = func.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args)
                        except Exception:
                            raw_args = {}
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id", f"toolu_{random.randint(1000000,9999999)}"),
                        "name": func.get("name", ""),
                        "input": raw_args,
                    })
            else:
                anthropic_reason = "end_turn" if currfinishreason == "stop" else ("max_tokens" if currfinishreason == "length" else "stop_sequence")
                if genout['stopreason'] == 2 and genout.get('stopseq_hit') in (genparams.get("stop_sequences") or []):
                    anthropic_reason = "stop_sequence"
                    anthropic_stopseq = genout['stopseq_hit']
                content_blocks = []
                if reasoningtxt and genparams.get('encapsulate_thinking', True):
                    content_blocks.append({"type": "thinking", "thinking": reasoningtxt})
                content_blocks.append({"type": "text", "text": recvtxt})
            res = {
                "id": f"msg_A{req_id_suffix}",
                "type": "message",
                "role": "assistant",
                "model": modelNameToReturn,
                "content": content_blocks,
                "stop_reason": anthropic_reason,
                "stop_sequence": anthropic_stopseq,
                "usage": {"input_tokens": prompttokens, "output_tokens": comptokens}
            }
        else: #kcpp format
            res = {"results": [{"text": recvtxt, "tool_calls": tool_calls, "finish_reason": currfinishreason, "logprobs":logprobsdict, "prompt_tokens": prompttokens, "completion_tokens": comptokens}]}

        try:
            return res
        except Exception as e:
            print(f"Generate: Error while generating: {e}")

    async def send_oai_sse_event(self, data):
        if data and data.strip()=="[DONE]":
            self._write_http_bytes(f'data: {data.strip()}\n\n'.encode())
        else:
            self._write_http_bytes(f'data: {data}\n\n'.encode())
        self.wfile.flush()

    async def send_oai_responses_sse_event(self, eventname, data):
        self._write_http_bytes(f'event: {eventname}\ndata: {data}\n\n'.encode())
        self.wfile.flush()

    def send_oai_responses_fake_stream(self, response):
        """Emit a completed tool-capable Responses result as valid SSE events."""
        sequence_number = 0
        response_id = response.get("id", "")

        def send_event(event_type, **payload):
            nonlocal sequence_number
            event = {"type": event_type, "sequence_number": sequence_number, **payload}
            sequence_number += 1
            self._write_http_bytes(f'event: {event_type}\ndata: {json.dumps(event)}\n\n'.encode())

        created_response = copy.deepcopy(response)
        created_response["status"] = "in_progress"
        created_response["completed_at"] = None
        created_response["output"] = []
        created_response["usage"] = None
        send_event("response.created", response=created_response)

        for output_index, item in enumerate(response.get("output", [])):
            added_item = copy.deepcopy(item)
            added_item["status"] = "in_progress"
            if item.get("type") == "message":
                added_item["content"] = []
            elif item.get("type") == "function_call":
                added_item["arguments"] = ""
            send_event("response.output_item.added", response_id=response_id,
                       output_index=output_index, item=added_item)

            if item.get("type") == "function_call":
                arguments = item.get("arguments", "")
                if arguments:
                    send_event("response.function_call_arguments.delta", response_id=response_id,
                               item_id=item.get("id", ""), output_index=output_index,
                               delta=arguments)
                send_event("response.function_call_arguments.done", response_id=response_id,
                           item_id=item.get("id", ""), output_index=output_index,
                           arguments=arguments)
            elif item.get("type") == "message":
                for content_index, part in enumerate(item.get("content", [])):
                    if part.get("type") != "output_text":
                        continue
                    empty_part = copy.deepcopy(part)
                    empty_part["text"] = ""
                    send_event("response.content_part.added", response_id=response_id,
                               item_id=item.get("id", ""), output_index=output_index,
                               content_index=content_index, part=empty_part)
                    text = part.get("text", "")
                    if text:
                        send_event("response.output_text.delta", response_id=response_id,
                                   item_id=item.get("id", ""), output_index=output_index,
                                   content_index=content_index, delta=text, logprobs=[])
                    send_event("response.output_text.done", response_id=response_id,
                               item_id=item.get("id", ""), output_index=output_index,
                               content_index=content_index, text=text, logprobs=[])
                    send_event("response.content_part.done", response_id=response_id,
                               item_id=item.get("id", ""), output_index=output_index,
                               content_index=content_index, part=part)

            send_event("response.output_item.done", response_id=response_id,
                       output_index=output_index, item=item)

        send_event("response.completed", response=response)
        self.wfile.flush()

    async def send_anthropic_sse_event(self, eventname, data):
        self._write_http_bytes(f'event: {eventname}\ndata: {data}\n\n'.encode())
        self.wfile.flush()

    async def send_kai_sse_event(self, data):
        self._write_http_bytes('event: message\n'.encode())
        self._write_http_bytes(f'data: {data}\n\n'.encode())
        self.wfile.flush()

    async def send_ollama_stream_event(self, data):
        self._write_http_bytes(f'{data}\n'.encode())
        self.wfile.flush()

    async def send_stream_keepalives(self, genparams, api_format, interval=15):
        """Keep long-running token streams alive during temporary model stalls.

        SSE comments are invisible to consumers. Ollama receives an empty,
        valid non-final NDJSON chunk. Actual token data remains unchanged.
        """
        try:
            while True:
                await asyncio.sleep(interval)
                if genparams.get('_sse_stream_finished', False):
                    return
                if genparams.get('_client_disconnected', False):
                    return

                if api_format == 2:
                    # KoboldAI Lite's native SSE parser expects an event: message
                    # frame with a JSON data line. An SSE comment heartbeat is not
                    # consumed by that parser, so send a no-op token event instead.
                    await self.send_kai_sse_event(json.dumps({"token": "", "finish_reason": None}))
                elif api_format == 6:
                    model_name = friendlymodelname
                    if autoswapmode and textName is not None:
                        model_name = textName
                    keepalive = {
                        "model": model_name,
                        "created_at": str(datetime.now(timezone.utc).isoformat()),
                        "response": "",
                        "done": False,
                    }
                    packet = json.dumps(keepalive).encode()
                    payload = packet + (b' ' * max(1, 2047 - len(packet))) + b'\n'
                elif api_format == 7:
                    model_name = friendlymodelname
                    if autoswapmode and textName is not None:
                        model_name = textName
                    keepalive = {
                        "model": model_name,
                        "created_at": str(datetime.now(timezone.utc).isoformat()),
                        "message": {"role": "assistant", "content": ""},
                        "done": False,
                    }
                    packet = json.dumps(keepalive).encode()
                    payload = packet + (b' ' * max(1, 2047 - len(packet))) + b'\n'
                else:
                    # An SSE comment is ignored by OpenAI, Responses, Anthropic,
                    # and other SSE clients; it cannot become assistant content.
                    payload = b': keepalive' + (b' ' * 2035) + b'\n\n'

                self._write_http_bytes(payload)
        except OSError as exc:
            self.close_connection = True
            if genparams.get('_keep_on_disconnect', False):
                genparams['_client_disconnected'] = True
                print(f"\nStream peer disconnected; generation will continue by request: {exc}")
            else:
                batch_request_id = genparams.get('_batch_request_id', -1)
                if batch_request_id >= 0:
                    handle.batch_generate_abort(batch_request_id)
                else:
                    handle.abort_generate()

    async def handle_sse_stream(self, genparams, api_format):
        global friendlymodelname, currfinishreason, thinkformats, tool_call_pairs, cached_chat_template
        global autoswapmode, textName, sttName, ttsName, embedName, musicName, imageName, mmprojName

        modelNameToReturn = friendlymodelname
        if autoswapmode and textName is not None:
            modelNameToReturn = textName

        using_openai_tools = genparams.get('using_openai_tools', False)
        req_id_suffix = genparams.get('oai_uniqueid',1)
        chatcmpl_id = f"chatcmpl-A{req_id_suffix}"
        cmpl_id = f"cmpl-A{req_id_suffix}"
        self.send_response(200)
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "keep-alive")
        stream_content_type = 'application/x-ndjson' if api_format == 6 or api_format == 7 else 'text/event-stream'
        self.end_headers(content_type=stream_content_type)
        genparams['_sse_stream_started'] = True

        # Responses tool calls need different event types, so buffer this case and
        # emit it through send_oai_responses_fake_stream after parsing completes.
        if api_format == 8 and using_openai_tools:
            genparams['sync_toolcall_stream_ineligible'] = True
            return

        # if tools, do not send anything else - OAI tool calls will be handled with fakestreaming!
        # only exception is if we know the exact toolcall tag to segment!
        tool_segment_tag = ""
        for start, end, required_match_txt, streamhandled in tool_call_pairs:
            if required_match_txt and cached_chat_template and required_match_txt not in cached_chat_template:
                continue
            if streamhandled and cached_chat_template and start in cached_chat_template:
                tool_segment_tag = start
                break
        if (api_format == 4 or api_format == 7 or api_format == 9) and using_openai_tools:
            if not genparams.get('_jinja_tool_formatting_used', False) or not tool_segment_tag:
                genparams['sync_toolcall_stream_ineligible'] = True
                return

        think_tag_buf = ""
        encap_in_thinking = False
        if genparams.get('already_started_thinking', False):
            encap_in_thinking = True
        encap_first_loop = True
        thinkpairs = json.loads(json.dumps(thinkformats))
        responses_first_loop = True
        anthropic_first_loop = True
        anthropic_thinking_block_open = False  # True while the thinking content_block is open
        anthropic_text_block_started = False   # True once the text content_block has been opened
        anthropic_block_index = 0              # current content block index for Anthropic SSE
        rseq_num = 0
        current_token = 0
        prompttokens = 0
        incomplete_token_buffer = bytearray()
        async_sleep_short = 0.02
        await asyncio.sleep(0.35) #anti race condition, prevent check from overtaking generate
        batch_request_id = genparams.get('_batch_request_id', -1)
        batch_final_result = None
        stopseq_hit = None

        try:
            tokenReserve = "" #keeps fully formed tokens that we cannot send out yet
            while True:
                if batch_request_id < 0:
                    batch_request_id = genparams.get('_batch_request_id', -1)
                if api_format in (3, 4) and genparams.get('_oai_generation_error', False):
                    break
                if genparams.get('_batch_expected', False) and batch_request_id < 0 and not genparams.get('_batch_fallback', False):
                    await asyncio.sleep(async_sleep_short)
                    continue
                using_batch_stream = batch_request_id >= 0
                streamDone = handle.batch_generate_has_finished(batch_request_id) if using_batch_stream else handle.has_finished() #exit next loop on done
                if streamDone and api_format in (3, 4) and genparams.get('_oai_generation_pending', False):
                    await asyncio.sleep(async_sleep_short) # wait for the request's success/error result
                    continue
                if streamDone:
                    if using_batch_stream and batch_final_result is None:
                        batch_final_result = handle.batch_generate_result(batch_request_id)
                    sr = batch_final_result.stopreason if using_batch_stream else handle.get_last_stop_reason()
                    currfinishreason = "error" if sr==-2 else ("stop" if sr in (1, 2) else "length")
                    if api_format in (3, 4) and (sr == -2 or (using_batch_stream and batch_final_result.status == 0)):
                        # The completed generation result will be sent as an error in do_POST.
                        break
                    prompttokens = batch_final_result.prompt_tokens if using_batch_stream else handle.get_last_input_count()
                tokenStr = ""
                streamcount = handle.batch_generate_stream_count(batch_request_id) if using_batch_stream else handle.get_stream_count()
                while current_token < streamcount:
                    token = handle.batch_generate_new_token(batch_request_id, current_token) if using_batch_stream else handle.new_token(current_token)

                    if token is None: # Token isnt ready yet, received nullpointer
                        break

                    current_token += 1
                    newbyte = ctypes.string_at(token)
                    incomplete_token_buffer += bytearray(newbyte)
                    tokenSeg = incomplete_token_buffer.decode("UTF-8","ignore")
                    incseq = is_incomplete_utf8_sequence(incomplete_token_buffer)
                    badFragment = (tokenSeg==" " and len(incomplete_token_buffer)>1) or incseq #partial incomplete unicode
                    if tokenSeg!="" and not badFragment:
                        incomplete_token_buffer.clear()
                        tokenStr += tokenSeg

                if tokenStr!="" or streamDone:
                    # split think tag handling
                    tokenStr = think_tag_buf + tokenStr
                    think_tag_buf = ""
                    if not streamDone and genparams.get('encapsulate_thinking', True):
                        tail = ""
                        for pair in thinkpairs:
                            for tag in (pair["start"], pair["end"]):
                                for n in range(1, len(tag)):
                                    if tokenStr.endswith(tag[:n]) and len(tag[:n]) > len(tail):
                                        tail = tag[:n]
                        if tail:
                            think_tag_buf = tail
                            tokenStr = tokenStr[:-len(tail)]
                    # end split think tag handling

                    sseq = genparams.get('stop_sequence', [])
                    trimstop = genparams.get('trim_stop', True)
                    if trimstop and not streamDone and string_contains_or_overlaps_sequence_substring(tokenStr,sseq):
                        tokenReserve += tokenStr
                        await asyncio.sleep(async_sleep_short) #if a stop sequence could trigger soon, do not send output
                    else:
                        if tokenStr!="" or tokenReserve!="":
                            tokenStr = tokenReserve + tokenStr
                            tokenReserve = ""

                            #apply trimming if needed
                            if trimstop:
                                for trim_str in sseq:
                                    sindex = tokenStr.find(trim_str)
                                    if sindex != -1 and trim_str!="":
                                        tokenStr = tokenStr[:sindex]
                                        stopseq_hit = trim_str

                            tokenStr, address_header_tail = split_address_header_tail(tokenStr, streamDone)
                            if address_header_tail:
                                tokenReserve += address_header_tail
                                if tokenStr == "":
                                    await asyncio.sleep(async_sleep_short)
                                    continue

                        sync_potential_toolcall_splitmatch = ""
                        if tokenStr!="" or streamDone:
                            if (api_format == 4 or api_format == 7 or api_format == 9) and using_openai_tools and tool_segment_tag and not streamDone and not genparams.get("sync_toolcall_potential_triggered", False) and tool_segment_tag not in tokenStr:
                                tail = ""
                                for n in range(1, len(tool_segment_tag)):
                                    prefix = tool_segment_tag[:n]
                                    if tokenStr.endswith(prefix) and len(prefix) > len(tail):
                                        tail = prefix
                                if tail:
                                    tokenReserve += tail
                                    tokenStr = tokenStr[:-len(tail)]
                                    if tokenStr == "":
                                        await asyncio.sleep(async_sleep_short)
                                        continue

                            # Tool boundary detection for tool-capable chat completions.
                            # if triggered, stop real streaming, and let the buffered fakestreaming take over
                            if (api_format == 4 or api_format == 7 or api_format == 9) and using_openai_tools:
                                tokenStr = tokenReserve + tokenStr
                                tokenReserve = ""
                                if tool_segment_tag in tokenStr:
                                    if not genparams.get("sync_toolcall_potential_triggered",False):
                                        sync_potential_toolcall_splitmatch = tool_segment_tag
                                        genparams['sync_toolcall_potential_triggered'] = True #if tool calls is triggered, rest will be sync fake streaming. we'll buffer it for later

                            need_split_final_msg = True if (currfinishreason is not None and streamDone and tokenStr!="") else False

                            # Hack for lcppui reasoning_content for thinking models
                            delta = {'role': 'assistant'}
                            if genparams.get('encapsulate_thinking', True):
                                if encap_in_thinking:
                                    foundend = False
                                    for pair in thinkpairs:
                                        if pair["end"] in tokenStr:
                                            encap_in_thinking = False
                                            foundend = True
                                            out1, out2 = tokenStr.split(pair["end"], 1)
                                            # Swallow any extraneous start tags that appear while already thinking
                                            if pair["start"] in out1:
                                                out1 = out1.replace(pair["start"], "")
                                            if out1:
                                                delta['reasoning_content'] = out1
                                            # Swallow any extraneous end tags that appear after already ending
                                            if pair["end"] in out2:
                                                out2 = out2.replace(pair["end"], "")
                                            if out2:
                                                delta['content'] = strip_address_headers(out2)
                                            break
                                    if not foundend:
                                        # Still thinking - swallow extraneous start tags from THIS pair only
                                        cleaned = tokenStr
                                        if pair["start"] in cleaned:
                                            cleaned = cleaned.replace(pair["start"], "")
                                        delta['reasoning_content'] = cleaned
                                else:
                                    # Not thinking. Let's see if a start tag appears in this chunk.
                                    matched_start = False
                                    for pair in thinkpairs:
                                        # Condition A: The prompt ended exactly with the start tag
                                        if encap_first_loop and genparams.get("prompt", "").endswith(pair["start"]):
                                            encap_in_thinking = True
                                            thinkpairs = [pair] # lock in this pair
                                            delta['reasoning_content'] = tokenStr
                                            matched_start = True
                                            break
                                        # Condition B: The start tag is inside this chunk
                                        elif pair["start"] in tokenStr:
                                            encap_in_thinking = True
                                            thinkpairs = [pair] # lock in this pair
                                            out1, out2 = tokenStr.split(pair["start"], 1)
                                            # Preserve text that came BEFORE the start tag
                                            if out1:
                                                delta['content'] = strip_address_headers(out1)
                                            if out2:
                                                delta['reasoning_content'] = out2
                                            # Edge Case: The end tag is ALSO in this exact same chunk (in out2)
                                            if pair["end"] in out2:
                                                encap_in_thinking = False
                                                out2_think, out2_content = out2.split(pair["end"], 1)
                                                # Overwrite reasoning with the exact thinking part
                                                delta['reasoning_content'] = out2_think
                                                # Append anything after the end tag to the content part
                                                if out2_content:
                                                    delta['content'] = delta.get('content', '') + strip_address_headers(out2_content)
                                            matched_start = True
                                            break
                                    # Condition C: No start tag found, just normal text
                                    # Swallow any extraneous end tags that appear while not thinking
                                    if not matched_start:
                                        cleaned = tokenStr
                                        # Only swallow stray end tags if we've already locked in a pair
                                        if len(thinkpairs) == 1 and thinkpairs[0]["end"] in cleaned:
                                            cleaned = cleaned.replace(thinkpairs[0]["end"], "")
                                        delta['content'] = strip_address_headers(cleaned)
                                encap_first_loop = False
                            else:
                                delta['content'] = strip_address_headers(tokenStr)

                            if genparams.get("sync_toolcall_potential_triggered",False) and delta: # if sync_toolcall_potential_triggered, buffer up the impending content chunk for tools in fakestreaming, in case toolcalls fail
                                ec = genparams.get("sync_toolcall_extra_content","")
                                erc = genparams.get("sync_toolcall_extra_reasoning_content","")
                                ec += delta.get("content","")
                                erc += delta.get("reasoning_content","")
                                if erc and sync_potential_toolcall_splitmatch and sync_potential_toolcall_splitmatch in erc:
                                    parts = erc.split(sync_potential_toolcall_splitmatch,1)
                                    erc = sync_potential_toolcall_splitmatch + parts[1]
                                    delta["reasoning_content"] = parts[0]
                                elif ec and sync_potential_toolcall_splitmatch and sync_potential_toolcall_splitmatch in ec:
                                    parts = ec.split(sync_potential_toolcall_splitmatch,1)
                                    ec = sync_potential_toolcall_splitmatch + parts[1]
                                    delta["content"] = parts[0]
                                genparams['sync_toolcall_extra_content'] = ec
                                genparams['sync_toolcall_extra_reasoning_content'] = erc
                                if not sync_potential_toolcall_splitmatch:
                                    if not streamDone:
                                        await asyncio.sleep(async_sleep_short)
                                        continue
                                    await asyncio.sleep(async_sleep_short)
                                    return

                            if api_format in (4, 9) and genparams.get('sync_toolcall_potential_triggered', False):
                                need_split_final_msg = False # the fake-stream path owns the final chunk
                            if need_split_final_msg: #we need to send one message without the finish reason, then send a finish reason with no msg to follow standards
                                if api_format == 4:  # if oai chat, set format to expected openai streaming response
                                    event_str = json.dumps({"id":chatcmpl_id,"object":"chat.completion.chunk","created":int(time.time()),"model":modelNameToReturn,"choices":[{"index":0,"finish_reason":None,"delta":delta}]})
                                    await self.send_oai_sse_event(event_str)
                                elif api_format == 3:  # non chat completions
                                    event_str = json.dumps({"id":cmpl_id,"object":"text_completion","created":int(time.time()),"model":modelNameToReturn,"choices":[{"index":0,"finish_reason":None,"text":tokenStr}]})
                                    await self.send_oai_sse_event(event_str)
                                elif api_format == 6 or api_format == 7:
                                    created_at = str(datetime.now(timezone.utc).isoformat())
                                    ollama_content = ""
                                    if api_format == 6:
                                        event_str = json.dumps({"model":modelNameToReturn,"created_at":created_at,"response":tokenStr,"done":False})
                                    else:
                                        ollama_content = delta.get("content", tokenStr) if delta else tokenStr
                                        event_str = json.dumps({"model":modelNameToReturn,"created_at":created_at,"message":{"role":"assistant","content":ollama_content},"done":False})
                                    if api_format == 6 or ollama_content:
                                        await self.send_ollama_stream_event(event_str)
                                elif api_format == 9:
                                    if anthropic_first_loop:
                                        await self.send_anthropic_sse_event("message_start", json.dumps({"type":"message_start","message":{"type":"message","id":f"msg_A{req_id_suffix}","role":"assistant","model":modelNameToReturn,"content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":prompttokens,"output_tokens":0}}}))
                                        anthropic_first_loop = False
                                    reasoning = delta.get("reasoning_content", "")
                                    content = delta.get("content", "")
                                    if reasoning and genparams.get('encapsulate_thinking', True):
                                        if not anthropic_thinking_block_open:
                                            await self.send_anthropic_sse_event("content_block_start", json.dumps({"type":"content_block_start","index":anthropic_block_index,"content_block":{"type":"thinking","thinking":""}}))
                                            anthropic_thinking_block_open = True
                                        await self.send_anthropic_sse_event("content_block_delta", json.dumps({"type":"content_block_delta","index":anthropic_block_index,"delta":{"type":"thinking_delta","thinking":reasoning}}))
                                    if content:
                                        if anthropic_thinking_block_open:
                                            await self.send_anthropic_sse_event("content_block_stop", json.dumps({"type":"content_block_stop","index":anthropic_block_index}))
                                            anthropic_thinking_block_open = False
                                            anthropic_block_index += 1
                                        if not anthropic_text_block_started:
                                            await self.send_anthropic_sse_event("content_block_start", json.dumps({"type":"content_block_start","index":anthropic_block_index,"content_block":{"type":"text","text":""}}))
                                            anthropic_text_block_started = True
                                        await self.send_anthropic_sse_event("content_block_delta", json.dumps({"type":"content_block_delta","index":anthropic_block_index,"delta":{"type":"text_delta","text":content}}))
                                else:
                                    event_str = json.dumps({"token": tokenStr, "finish_reason":None})
                                    await self.send_kai_sse_event(event_str)
                                tokenStr = "" # now the final finish reason can be sent alone
                                if delta and 'role' in delta:
                                    delta = {'role':delta["role"],'content':''}
                            if api_format == 4:  # if oai chat, set format to expected openai streaming response
                                if streamDone and ("logprobs" in genparams and genparams["logprobs"]): # this is a hack that sends an extra message containing ALL the logprobs
                                    lastlogprobs = handle.last_logprobs()
                                    logprobsdict = parse_last_logprobs(lastlogprobs)
                                    addonstr = json.dumps({"id":chatcmpl_id,"object":"chat.completion.chunk","created":int(time.time()),"model":modelNameToReturn,"choices":[{"index":0,"finish_reason":None,"delta":{'role':'assistant','content':''},"logprobs":logprobsdict}]})
                                    await self.send_oai_sse_event(addonstr)
                                finish_reason = currfinishreason if streamDone and not genparams.get('sync_toolcall_potential_triggered', False) else None
                                event_str = json.dumps({"id":chatcmpl_id,"object":"chat.completion.chunk","created":int(time.time()),"model":modelNameToReturn,"choices":[{"index":0,"finish_reason":finish_reason,"delta":delta}]})
                                genparams['sync_toolcall_first_role_sent'] = True
                                await self.send_oai_sse_event(event_str)
                            elif api_format == 3:  # non chat completions
                                if streamDone and ("logprobs" in genparams and genparams["logprobs"]): # this is a hack that sends an extra message containing ALL the logprobs
                                    lastlogprobs = handle.last_logprobs()
                                    logprobsdict = parse_last_logprobs(lastlogprobs)
                                    addonstr = json.dumps({"id":cmpl_id,"object":"text_completion","created":int(time.time()),"model":modelNameToReturn,"choices":[{"index":0,"finish_reason":None,"text":"","logprobs":logprobsdict}]})
                                    await self.send_oai_sse_event(addonstr)
                                event_str = json.dumps({"id":cmpl_id,"object":"text_completion","created":int(time.time()),"model":modelNameToReturn,"choices":[{"index":0,"finish_reason":currfinishreason if streamDone else None,"text":tokenStr}]})
                                await self.send_oai_sse_event(event_str)
                            elif api_format == 6 or api_format == 7: # Ollama newline-delimited JSON streaming
                                created_at = str(datetime.now(timezone.utc).isoformat())
                                ollama_content = delta.get("content", tokenStr) if api_format == 7 and delta else tokenStr
                                if tokenStr and (api_format == 6 or ollama_content):
                                    if api_format == 6:
                                        event_str = json.dumps({"model":modelNameToReturn,"created_at":created_at,"response":tokenStr,"done":False})
                                    else:
                                        event_str = json.dumps({"model":modelNameToReturn,"created_at":created_at,"message":{"role":"assistant","content":ollama_content},"done":False})
                                    await self.send_ollama_stream_event(event_str)
                                if streamDone:
                                    prompttokens = batch_final_result.prompt_tokens if using_batch_stream else handle.get_last_input_count()
                                    completion_tokens = current_token
                                    final_chunk = {"model":modelNameToReturn,"created_at":created_at,"done":True,"done_reason":currfinishreason,"total_duration":1,"load_duration":1,"prompt_eval_count":prompttokens,"prompt_eval_duration":1,"eval_count":completion_tokens,"eval_duration":1}
                                    if api_format == 6:
                                        finalraw = handle.batch_generate_pending_output(batch_request_id) if using_batch_stream else handle.get_pending_output()
                                        finaltxt = finalraw.decode("UTF-8", "ignore")
                                        oldprompt = genparams.get('ollamabodyprompt', "")
                                        final_chunk["response"] = ""
                                        final_chunk["context"] = tokenize_ids(oldprompt+finaltxt,False)
                                    else:
                                        final_chunk["message"] = {"role":"assistant","content":""}
                                    await self.send_ollama_stream_event(json.dumps(final_chunk))
                            elif api_format == 8: #oai-responses
                                resp_id = f"resp-A{genparams.get('oai_uniqueid', 1)}"
                                item_id = f"msg_0{genparams.get('oai_uniqueid', 1)}"
                                # Send response.created once at the start (only on first iteration)
                                if responses_first_loop:
                                    res = self.prepare_basic_responses_body(resp_id, genparams)
                                    res["status"] = "in_progress"
                                    res["output"] = []
                                    created_event = json.dumps({"type": "response.created", "response": res, "sequence_number":rseq_num})
                                    rseq_num += 1
                                    await self.send_oai_responses_sse_event("response.created",created_event)
                                    # response.output_item.added
                                    item_added = json.dumps({"type": "response.output_item.added", "output_index": 0, "sequence_number":rseq_num, "item": { "type": "message", "id": item_id, "status": "in_progress", "role": "assistant", "content": []}})
                                    rseq_num += 1
                                    await self.send_oai_responses_sse_event("response.output_item.added",item_added)
                                    # content_part.added
                                    part_added = json.dumps({"type": "response.content_part.added", "item_id": item_id, "output_index": 0, "sequence_number":rseq_num, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})
                                    rseq_num += 1
                                    await self.send_oai_responses_sse_event("response.content_part.added",part_added)
                                    responses_first_loop = False
                                if tokenStr != "" or streamDone:
                                    if tokenStr != "":
                                        delta_event = json.dumps({"type": "response.output_text.delta", "item_id": item_id, "output_index": 0, "sequence_number":rseq_num, "logprobs":[], "content_index": 0, "delta": tokenStr})
                                        rseq_num += 1
                                        await self.send_oai_responses_sse_event("response.output_text.delta",delta_event)
                                    if streamDone:
                                        # content_part.done, reply full text
                                        await asyncio.sleep(async_sleep_short)
                                        finalraw = handle.batch_generate_pending_output(batch_request_id) if using_batch_stream else handle.get_pending_output()
                                        finaltxt = finalraw.decode("UTF-8", "ignore")
                                        await asyncio.sleep(async_sleep_short)
                                        done_event = json.dumps({"type": "response.output_text.done", "item_id": item_id, "output_index": 0, "sequence_number":rseq_num, "content_index": 0, "text": finaltxt})
                                        rseq_num += 1
                                        await self.send_oai_responses_sse_event("response.output_text.done",done_event)
                                        # response.output_item.done
                                        item_done = json.dumps({"type": "response.output_item.done", "output_index": 0, "sequence_number":rseq_num, "item": { "type": "message", "id": item_id, "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": finaltxt, "annotations": [], "logprobs": []}]}})
                                        rseq_num += 1
                                        await self.send_oai_responses_sse_event("response.output_item.done",item_done)
                                        usage_pp = batch_final_result.prompt_tokens if using_batch_stream else handle.get_last_input_count()
                                        usage_gen = current_token
                                        res = self.prepare_basic_responses_body(resp_id,genparams)
                                        res["completed_at"] = int(time.time())
                                        res["status"] = "completed" if currfinishreason != "error" else "failed"
                                        res["output"] = [{"type": "message", "id": item_id, "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": finaltxt, "annotations": [], "logprobs": []}]}]
                                        res["usage"] = {"input_tokens": usage_pp,"input_tokens_details":{"cached_tokens":0}, "output_tokens": usage_gen, "output_tokens_details":{"reasoning_tokens":0}, "total_tokens": usage_pp + usage_gen}
                                        completed_event = json.dumps({"type": "response.completed", "response": res, "sequence_number":rseq_num})
                                        rseq_num += 1
                                        await self.send_oai_responses_sse_event("response.completed",completed_event)
                            elif api_format == 9: # Anthropic Streaming Format
                                if anthropic_first_loop:
                                    await self.send_anthropic_sse_event("message_start", json.dumps({"type":"message_start","message":{"type":"message","id":f"msg_A{req_id_suffix}","role":"assistant","model":modelNameToReturn,"content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":prompttokens,"output_tokens":0}}}))
                                    anthropic_first_loop = False
                                if not genparams.get("sync_toolcall_potential_triggered", False) or sync_potential_toolcall_splitmatch:
                                    reasoning = delta.get("reasoning_content", "")
                                    content = delta.get("content", "")
                                    if reasoning and genparams.get('encapsulate_thinking', True):
                                        if not anthropic_thinking_block_open:
                                            await self.send_anthropic_sse_event("content_block_start", json.dumps({"type":"content_block_start","index":anthropic_block_index,"content_block":{"type":"thinking","thinking":""}}))
                                            anthropic_thinking_block_open = True
                                        await self.send_anthropic_sse_event("content_block_delta", json.dumps({"type":"content_block_delta","index":anthropic_block_index,"delta":{"type":"thinking_delta","thinking":reasoning}}))
                                    if content:
                                        if anthropic_thinking_block_open:
                                            await self.send_anthropic_sse_event("content_block_stop", json.dumps({"type":"content_block_stop","index":anthropic_block_index}))
                                            anthropic_thinking_block_open = False
                                            anthropic_block_index += 1
                                        if not anthropic_text_block_started:
                                            await self.send_anthropic_sse_event("content_block_start", json.dumps({"type":"content_block_start","index":anthropic_block_index,"content_block":{"type":"text","text":""}}))
                                            anthropic_text_block_started = True
                                        await self.send_anthropic_sse_event("content_block_delta", json.dumps({"type":"content_block_delta","index":anthropic_block_index,"delta":{"type":"text_delta","text":content}}))
                                if streamDone and not genparams.get("sync_toolcall_potential_triggered", False):
                                    # normal end (no tool call triggered) — close any open blocks and finish
                                    anthropic_reason = "end_turn" if currfinishreason == "stop" else ("max_tokens" if currfinishreason == "length" else "stop_sequence")
                                    anthropic_stopseq = stopseq_hit if (sr == 2 and stopseq_hit in (genparams.get("stop_sequences") or [])) else None
                                    if anthropic_stopseq is not None:
                                        anthropic_reason = "stop_sequence"
                                    if anthropic_thinking_block_open:
                                        await self.send_anthropic_sse_event("content_block_stop", json.dumps({"type":"content_block_stop","index":anthropic_block_index}))
                                        anthropic_thinking_block_open = False
                                        anthropic_block_index += 1
                                    if not anthropic_text_block_started:
                                        # edge case: stream ended with only thinking or no content at all — open a text block so we always close one
                                        await self.send_anthropic_sse_event("content_block_start", json.dumps({"type":"content_block_start","index":anthropic_block_index,"content_block":{"type":"text","text":""}}))
                                    await self.send_anthropic_sse_event("content_block_stop", json.dumps({"type":"content_block_stop","index":anthropic_block_index}))
                                    await self.send_anthropic_sse_event("message_delta", json.dumps({"type":"message_delta","delta":{"stop_reason":anthropic_reason,"stop_sequence":anthropic_stopseq},"usage":{"input_tokens":prompttokens,"output_tokens":current_token}}))
                                    await self.send_anthropic_sse_event("message_stop", json.dumps({"type":"message_stop"}))
                            else:
                                event_str = json.dumps({"token": tokenStr, "finish_reason":currfinishreason})
                                await self.send_kai_sse_event(event_str)
                            tokenStr = ""
                        else:
                            await asyncio.sleep(async_sleep_short)
                else:
                    await asyncio.sleep(async_sleep_short) #this should keep things responsive

                if streamDone:
                    if api_format in (4, 9) and genparams.get('sync_toolcall_potential_triggered', False):
                        return # finish and usage follow after the buffered tool calls are parsed
                    if api_format == 4 or api_format == 3:  # if oai chat, send last [DONE] message consistent with openai format
                        strop = genparams.get("stream_options",None)
                        if (strop and strop.get("include_usage",False)):  # Send a final chunk with usage info, only if requested
                            usage_obj = {"prompt_tokens": prompttokens, "completion_tokens": current_token, "total_tokens": (prompttokens + current_token)}
                            if api_format == 4:
                                usage_str = json.dumps({"id":chatcmpl_id,"object":"chat.completion.chunk","created":int(time.time()),"model":modelNameToReturn,"choices":[],"usage":usage_obj})
                            else:
                                usage_str = json.dumps({"id":cmpl_id,"object":"text_completion","created":int(time.time()),"model":modelNameToReturn,"choices":[],"usage":usage_obj})
                            await self.send_oai_sse_event(usage_str)
                        await self.send_oai_sse_event('[DONE]')
                        await asyncio.sleep(async_sleep_short)
                    genparams['_sse_stream_finished'] = not genparams.get('sync_toolcall_potential_triggered', False)
                    break
        except Exception as ex:
            print("Token streaming was interrupted or aborted!")
            print(ex)
            if genparams.get('_keep_on_disconnect', False) and isinstance(ex, OSError): #client is gone, let the generation finish
                genparams['_client_disconnected'] = True
            elif batch_request_id >= 0:
                handle.batch_generate_abort(batch_request_id)
            else:
                handle.abort_generate()
            await asyncio.sleep(0.1) #short delay
        finally:
            if api_format == 9:
                genparams['_anthropic_stream_state'] = (not anthropic_first_loop, anthropic_block_index,
                                                       anthropic_thinking_block_open or anthropic_text_block_started)
            if batch_request_id >= 0:
                handle.batch_generate_release(batch_request_id)
                genparams.pop('_batch_request_id', None)
            genparams.pop('_batch_expected', None)
            genparams.pop('_batch_fallback', None)

        # flush buffers, sleep a bit to make sure all data sent, and then force close the connection
        self.wfile.flush()
        await asyncio.sleep(0.05)
        self.close_connection = True
        await asyncio.sleep(0.05)

    async def monitor_connection(self, cancel_fn): #Poll the socket to detect client disconnection
        import select
        import ssl
        sock = self.connection
        # SSLSocket.recv rejects MSG_PEEK. Readability alone is not a disconnect.
        if isinstance(sock, ssl.SSLSocket):
            return
        loop = asyncio.get_event_loop()
        def check_connection_closed():
            try:
                readable, _, exceptional = select.select([sock], [], [sock], 0)
                if exceptional:
                    return True
                if readable:
                    dontwait = getattr(socket, "MSG_DONTWAIT", 0)
                    data = sock.recv(1, socket.MSG_PEEK | dontwait)
                    if len(data) == 0:
                        return True
                return False
            except (BlockingIOError, InterruptedError):
                return False
            except OSError:
                return True
        while True:
            try:
                await asyncio.sleep(0.5)
                disconnected = await loop.run_in_executor(None, check_connection_closed)
                if disconnected:
                    if args.debugmode:
                        print("\nClient disconnected unexpectedly, aborting...")
                    cancel_fn()
                    return
            except Exception:
                return

    async def handle_request(self, genparams, api_format, stream_flag):
        tasks = []
        self._stream_write_active = bool(stream_flag)
        recovery_genkey = str(genparams.get('genkey', '') or '').strip()
        recovery_enabled = bool(stream_flag and recovery_genkey and genparams.get('_keep_on_disconnect', False))
        if recovery_enabled:
            generation_recovery_store.begin(recovery_genkey, api_format)
        generate_task = None
        genparams["oai_uniqueid"] = random.randint(1000000, 9999999)
        for key in ('_sse_stream_started', '_sse_stream_finished', '_oai_generation_pending', '_oai_generation_error', '_anthropic_stream_state', '_client_disconnected', '_json_keepalive_started'):
            genparams.pop(key, None)
        monitor_task = None
        stream_keepalive_task = None
        json_keepalive_task = None
        batch_expected = genparams.get('_batch_expected', False)

        def disconnected():
            genparams['_client_disconnected'] = True
            self.close_connection = True

        async def monitor_generation():
            await self.monitor_connection(disconnected)
            if genparams.get('_keep_on_disconnect', False):
                if genparams.get('_client_disconnected', False):
                    print("\nClient disconnected, but keep_text_gen_on_disconnect is set, generation continues.")
                return
            # Keep waiting for the generator to finish. An early abort can be
            # reset during native startup, or precede publication of a batch ID.
            while genparams.get('_client_disconnected', False) and not generate_task.done():
                batch_request_id = genparams.get('_batch_request_id', -1)
                if batch_request_id >= 0:
                    handle.batch_generate_abort(batch_request_id)
                elif not batch_expected:
                    handle.abort_generate()
                # Never use a global abort for an expected batch without an ID:
                # it may be starting or already released by the worker thread.
                await asyncio.sleep(0.1)

        async def run_generation():
            try:
                return await self.generate_text(genparams, api_format, stream_flag)
            except Exception as ex:
                _device_loss_recovery_schedule(ex)
                if api_format not in (3, 4):
                    raise
                print(f"Generate: Error while generating: {ex}")
                genparams['_oai_generation_error'] = True
                handle.abort_generate()
                return self.make_openai_generation_error()

        try:
            if stream_flag:
                tasks.append(self.handle_sse_stream(genparams, api_format))
            generate_task = asyncio.create_task(run_generation())
            tasks.append(generate_task)
            monitor_task = asyncio.create_task(monitor_generation())
            if stream_flag and api_format in (2, 3, 4, 6, 7, 8, 9):
                stream_keepalive_task = asyncio.create_task(
                    self.send_stream_keepalives(genparams, api_format, interval=15)
                )
            elif not stream_flag and self.headers.get('X-KoboldCpp-Keepalive', '').lower() == 'true':
                def start_keepalive():
                    # Commit headers only if the request outlasts the first
                    # interval. Fast errors can still return their HTTP status.
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header('connection', 'close')
                    self.send_header('X-Accel-Buffering', 'no')
                    self.end_headers(content_type='application/json')
                    genparams['_json_keepalive_started'] = True

                json_keepalive_task = asyncio.create_task(
                    self.send_json_keepalives(disconnected, interval=15, start_fn=start_keepalive))
            await asyncio.gather(*tasks)
            generate_result = generate_task.result()
            if recovery_enabled:
                if isinstance(generate_result, dict) and not generate_result.get('error'):
                    generation_recovery_store.complete(recovery_genkey, generate_result)
                else:
                    generation_recovery_store.fail(recovery_genkey, "Generation completed without a recoverable response.")
            return generate_result
        except OSError as cae: # handle Winsock and other transport failures uniformly
            print("An ongoing connection was aborted or interrupted!")
            print(cae)
            if genparams.get('_keep_on_disconnect', False):
                disconnected()
                try:
                    if generate_task is None:
                        raise RuntimeError("Generation task was not started before the client disconnected.")
                    recovered_result = await generate_task
                    if recovery_enabled:
                        if isinstance(recovered_result, dict) and not recovered_result.get('error'):
                            generation_recovery_store.complete(recovery_genkey, recovered_result)
                        else:
                            generation_recovery_store.fail(recovery_genkey, "Generation ended without a recoverable response.")
                except Exception as ex:
                    if recovery_enabled:
                        generation_recovery_store.fail(recovery_genkey, str(ex))
                    print(f"Generation failed after client disconnected: {ex}")
            else:
                handle.abort_generate()
                await asyncio.sleep(0.1) #short delay
        except Exception as e:
            _device_loss_recovery_schedule(e)
            print(e)
            if recovery_enabled:
                generation_recovery_store.fail(recovery_genkey, str(e))
            if api_format in (3, 4):
                handle.abort_generate()
                return self.make_openai_generation_error()
        finally:
            if monitor_task and not monitor_task.done():
                monitor_task.cancel()
                try:
                    await monitor_task
                except asyncio.CancelledError:
                    pass
            if stream_keepalive_task:
                if not stream_keepalive_task.done():
                    stream_keepalive_task.cancel()
                try:
                    await stream_keepalive_task
                except (asyncio.CancelledError, OSError):
                    pass
            if json_keepalive_task:
                if not json_keepalive_task.done():
                    json_keepalive_task.cancel()
                try:
                    await json_keepalive_task
                except (asyncio.CancelledError, OSError):
                    pass
            self._stream_write_active = False

    async def send_json_keepalives(self, cancel_fn, interval=50, start_fn=None):
        # Leading whitespace is valid JSON. Padding also helps small proxy buffers
        # make progress; it cannot bypass a proxy's absolute request time limit.
        try:
            while True:
                await asyncio.sleep(interval)
                if start_fn:
                    start_fn()
                    start_fn = None
                self._write_http_bytes(b' ' * 2047 + b'\n')
                self.wfile.flush()
        except OSError:
            if cancel_fn:
                cancel_fn()

    async def handle_image_request(self, generate_fn, param, cancel_fn, keepalive=False):
        monitor_task = None
        keepalive_task = None
        try:
            if cancel_fn:
                monitor_task = asyncio.create_task(self.monitor_connection(cancel_fn))
            if keepalive:
                keepalive_task = asyncio.create_task(self.send_json_keepalives(cancel_fn))
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, generate_fn, param)
            return result
        except (BrokenPipeError, ConnectionAbortedError) as cae: # attempt to abort if connection lost
            print("An ongoing connection was aborted or interrupted!")
            print(cae)
            if cancel_fn:
                cancel_fn()
            await asyncio.sleep(0.1) #short delay
        except Exception as e:
            print(e)
            raise
        finally:
            if monitor_task and not monitor_task.done():
                monitor_task.cancel()
                try:
                    await monitor_task
                except asyncio.CancelledError:
                    pass
            if keepalive_task:
                if not keepalive_task.done():
                    keepalive_task.cancel()
                try:
                    await keepalive_task
                except (asyncio.CancelledError, OSError):
                    pass

    def get_multiplayer_idle_state(self,userid):
        if modelbusy.locked() or batched_request_runner_count>0:
            return False
        for key, value in multiplayer_lastactive.items():
            if key!=userid and time.time()-value<6: #6s to idle
                return False
        return True

    def secure_endpoint(self): #returns false if auth fails. caller should exit
        #handle password stuff
        auth_ok = header_password_matches(self.headers, password, args.adminpassword)
        if auth_ok is False:
            self.send_response(401)
            self.end_headers(content_type='application/json')
            self._write_http_bytes(json.dumps({"detail": {
                    "error": "Unauthorized",
                    "msg": "Authentication key is missing or invalid.",
                    "type": "unauthorized",
                }}).encode())
            return False
        return True

    def noscript_webui(self):
        global modelbusy, sslvalid, batched_request_runner_count
        parsed_url = urllib.parse.urlparse(self.path)
        parsed_dict = urllib.parse.parse_qs(parsed_url.query)
        reply = ""
        status = str(parsed_dict['status'][0]) if 'status' in parsed_dict else "Ready To Generate"
        prompt = str(parsed_dict['prompt'][0]) if 'prompt' in parsed_dict else ""
        chatmsg = str(parsed_dict['chatmsg'][0]) if 'chatmsg' in parsed_dict else ""
        imgprompt = str(parsed_dict['imgprompt'][0]) if 'imgprompt' in parsed_dict else ""
        max_length = int(parsed_dict['max_length'][0]) if 'max_length' in parsed_dict else 100
        temperature = float(parsed_dict['temperature'][0]) if 'temperature' in parsed_dict else 0.7
        top_k = int(parsed_dict['top_k'][0]) if 'top_k' in parsed_dict else 100
        top_p = float(parsed_dict['top_p'][0]) if 'top_p' in parsed_dict else 0.9
        rep_pen = float(parsed_dict['rep_pen'][0]) if 'rep_pen' in parsed_dict else 1.0
        ban_eos_token = int(parsed_dict['ban_eos_token'][0]) if 'ban_eos_token' in parsed_dict else 0
        steps = int(parsed_dict['steps'][0]) if 'steps' in parsed_dict else 25
        cfg = int(parsed_dict['cfg'][0]) if 'cfg' in parsed_dict else 7
        genbtnval = (parsed_dict['generate'][0] if 'generate' in parsed_dict else "")
        gencommand = (genbtnval=="Generate" or genbtnval=="Send")
        chatmode = int(parsed_dict['chatmode'][0]) if 'chatmode' in parsed_dict else 0
        imgmode = int(parsed_dict['imgmode'][0]) if 'imgmode' in parsed_dict else 0
        human_name = str(parsed_dict['human_name'][0]) if 'human_name' in parsed_dict else "User"
        bot_name = str(parsed_dict['bot_name'][0]) if 'bot_name' in parsed_dict else "Assistant"
        stops = []
        prefix = ""
        if chatmode:
            ban_eos_token = False
            prompt = prompt.replace("1HdNl1","\n")
            if chatmsg:
                prompt += f"\n{human_name}: {chatmsg}\n{bot_name}:"
            else:
                gencommand = False
            stops = [f"\n{human_name}:",f"\n{bot_name}:"]
            prefix = f"[This is a chat conversation log between {human_name} and {bot_name}.]\n"
        elif imgmode:
            if imgprompt:
                prompt = imgprompt
                max_length = 1
            else:
                gencommand = False

        if modelbusy.locked() or batched_request_runner_count>0:
            status = "Model is currently busy, try again later."
        elif gencommand:
            if prompt=="" or max_length<=0:
                status = "Need a valid prompt and length to generate."
            else:
                if max_length>512:
                    max_length = 512
                epurl = get_my_epurl()
                if imgmode and imgprompt:
                    gen_payload = {"prompt":{"3":{"class_type": "KSampler","inputs":{"cfg":cfg,"steps":steps,"latent_image":["5", 0],"positive": ["6", 0]}},"5":{"class_type": "EmptyLatentImage","inputs":{"height":512,"width":512}},"6":{"class_type": "CLIPTextEncode","inputs":{"text":imgprompt}}}}
                    respjson = make_url_request(f'{epurl}/prompt', gen_payload)
                else:
                    gen_payload = {"prompt": prefix+prompt,"max_length": max_length,"temperature": temperature,"top_k": top_k,"top_p": top_p,"rep_pen": rep_pen,"ban_eos_token":ban_eos_token, "stop_sequence":stops}
                    respjson = make_url_request(f'{epurl}/api/v1/generate', gen_payload)
                    reply = respjson["results"][0]["text"]
                    if chatmode:
                        reply = " "+reply.strip()
                status = "Generation Completed"

            if "generate" in parsed_dict:
                del parsed_dict["generate"]
            if "chatmsg" in parsed_dict:
                del parsed_dict["chatmsg"]
            if "imgprompt" in parsed_dict:
                del parsed_dict["imgprompt"]
            parsed_dict["prompt"] = prompt + reply
            parsed_dict["status"] = status
            parsed_dict["chatmode"] = ("1" if chatmode else "0")
            parsed_dict["imgmode"] = ("1" if imgmode else "0")
            updated_query_string = urllib.parse.urlencode(parsed_dict, doseq=True)
            updated_path = parsed_url._replace(query=updated_query_string).geturl()
            self.path = updated_path
            time.sleep(0.5) #short delay
            self.send_response(302)
            self.send_header("location", self.path)
            self.end_headers(content_type='text/html')
            return

        imgbtn = '''<form action="/noscript" style="display: inline;">
        <input type="hidden" name="imgmode" value="1">
        <input type="submit" value="Image Mode">
        </form>'''

        def escape_html(value):
            return html.escape(str(value), quote=True)

        bodycontent = f'''<b><u>{"Image Mode" if imgmode else ("Chat Mode" if chatmode else "Story Mode")}</u></b><br>'''
        optionscontent = ""
        if imgmode:
            randimg = f'<img src="view_image{random.randint(100, 999)}.png" width="320" width="320">'
            bodycontent += f'''<p>Generated Image: {escape_html(prompt) if prompt else "None"}</p>
            {randimg if prompt else ""}<br>
            <label>Image Prompt: </label><input type="text" size="40" value="" name="imgprompt">
            <input type="hidden" name="generate" value="Generate" />
            <input type="submit" value="Generate"> (Be patient)'''
        elif chatmode:
            safe_human_name = escape_html(human_name)
            safe_bot_name = escape_html(bot_name)
            oldconvo = escape_html(prompt.strip())
            oldconvo = oldconvo.replace(f"{safe_human_name}:", f"<b>{safe_human_name}:</b>")
            oldconvo = oldconvo.replace(f"{safe_bot_name}:", f"<b>{safe_bot_name}:</b>")
            oldconvo = oldconvo.replace("\n", "<br>")
            oldconvo += f'''<input type="hidden" name="human_name" value="{safe_human_name}"><input type="hidden" name="bot_name" value="{safe_bot_name}">'''
            newconvo = '''Start a new conversation.<br>
            <label>Your Name: </label> <input type="text" size="10" value="User" name="human_name"><br>
            <label>Bot Name: </label> <input type="text" size="10" value="Assistant" name="bot_name"><br>'''
            clnprompt = prompt.replace("\n","1HdNl1")
            bodycontent += f'''<p>{newconvo if prompt=="" else oldconvo}</p>
            <input type="hidden" name="prompt" value="{escape_html(clnprompt)}">
            <label>Say: </label><input type="text" size="40" value="" name="chatmsg">
            <input type="hidden" name="generate" value="Send" />
            <input type="submit" value="Send"> (Be patient)'''
        else:
            bodycontent += f'''
<textarea name="prompt" cols="60" rows="8" wrap="soft" placeholder="Enter Prompt Here">{escape_html(prompt)}</textarea><br>
<input type="hidden" name="generate" value="Generate" />
<input type="submit" value="Generate"> (Be patient)
'''
        if not imgmode:
            optionscontent = f'''<label>Gen. Amount</label> <input type="text" size="4" value="{max_length}" name="max_length"><br>
            <label>Temperature</label> <input type="text" size="4" value="{temperature}" name="temperature"><br>
            <label>Top-K</label> <input type="text" size="4" value="{top_k}" name="top_k"><br>
            <label>Top-P</label> <input type="text" size="4" value="{top_p}" name="top_p"><br>
            <label>Rep. Pen</label> <input type="text" size="4" value="{rep_pen}" name="rep_pen"><br>
            <label>Prevent EOS</label> <input type="checkbox" name="ban_eos_token" value="1" {"checked" if ban_eos_token else ""}><br>'''
        else:
            optionscontent = f'''<label>Steps</label> <input type="text" size="4" value="{steps}" name="steps"><br>
            <label>Cfg. Scale</label> <input type="text" size="4" value="{cfg}" name="cfg"><br>'''

        caps = get_capabilities()
        finalhtml = f'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KoboldCpp NoScript Mode</title></head><body>
<h2>KoboldCpp NoScript Mode</h2>
<div>
<p>KoboldCpp can be used without Javascript enabled, however this is not recommended.
<br>If you have Javascript, please use <a href="/">KoboldAI Lite WebUI</a> instead.</p><hr>
<form action="/noscript">
{bodycontent}
<hr>
<b>{escape_html(status)}</b><br>
<hr>
{optionscontent}
<input type="hidden" name="chatmode" value="{chatmode}">
<input type="hidden" name="imgmode" value="{imgmode}">
</form>
<hr>
<div style="display: inline-block;">
Change Mode<br>
<form action="/noscript" style="display: inline;">
<input type="submit" value="Story Mode">
</form>
<form action="/noscript" style="display: inline;">
<input type="hidden" name="chatmode" value="1">
<input type="submit" value="Chat Mode">
</form>
{imgbtn if ("txt2img" in caps and caps["txt2img"]) else ""}
</div>
</div>
</body></html>'''
        finalhtml = finalhtml.encode('utf-8')
        self.send_response(200)
        self.send_header('content-length', str(len(finalhtml)))
        self.end_headers(content_type='text/html')
        self._write_http_bytes(finalhtml)

    def do_GET(self):
        global embedded_kailite, embedded_kcpp_docs, embedded_kcpp_sdui, embedded_kailite_gz, embedded_kcpp_docs_gz, embedded_kcpp_sdui_gz, embedded_lcpp_ui_gz, embedded_musicui, embedded_musicui_gz
        global last_req_time, start_time, cached_chat_template, cached_sd_info, has_vision_support, has_audio_support, has_whisper, friendlymodelname
        global savedata_obj, has_multiplayer, multiplayer_turn_major, multiplayer_turn_minor, multiplayer_story_data_compressed, multiplayer_dataformat, multiplayer_lastactive, maxctx, maxhordelen, friendlymodelname, lastuploadedcomfyimg, lastgeneratedcomfyimg, lastgeneratedcachedpayload, lastgeneratedcachedpayloadkey, currgenimgkey, KcppVersion, totalgens, preloaded_story, exitcounter, currentusergenkey, friendlysdmodelname, fullsdmodelpath, password, friendlyembeddingsmodelname, voicelist
        global autoswapmode, textName, sttName, ttsName, embedName, musicName, imageName, mmprojName

        clean_path = self.path.split("?")[0] #for cases where we do not want query params
        if clean_path=="/lcpp": #fix for svelte redirect issues, browser path needs to end with slash
            clean_path = "/lcpp/"
            self.send_response(302)
            self.send_header("location", clean_path)
            self.end_headers(content_type='text/html')
            return None

        clean_path = clean_path.rstrip('/')
        if clean_path == '/api/extra/device-recovery/status':
            if not self.secure_endpoint():
                return
            payload = _device_loss_recovery_status_payload()
            response_body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(200)
            self.send_header('content-length', str(len(response_body)))
            self.end_headers(content_type='application/json')
            self._write_http_bytes(response_body)
            return
        if clean_path == '/api/extra/mcp/reload/status':
            if not self.secure_endpoint():
                return
            with mcp_reload_state_lock:
                payload = dict(mcp_reload_state)
            response_body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(200)
            self.send_header('content-length', str(len(response_body)))
            self.end_headers(content_type='application/json')
            self._write_http_bytes(response_body)
            return
        if clean_path in ('/api/extra/mcp/catalog', '/api/extra/mcp/capabilities'):
            if not self.secure_endpoint():
                return
            payload = mcp_capability_registry.describe()
            response_body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(200)
            self.send_header('content-length', str(len(response_body)))
            self.end_headers(content_type='application/json')
            self._write_http_bytes(response_body)
            return
        if clean_path.startswith('/api/extra/context-management/'):
            if not self.secure_endpoint():
                return
            try:
                payload = context_management.get(
                    clean_path, self.headers, parallelrequests=args.parallelrequests
                )
                status_code = 200
            except Exception as exc:
                status_code, payload = context_management.error_payload(exc)
            response_body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(status_code)
            self.send_header('content-length', str(len(response_body)))
            self.end_headers(content_type='application/json')
            self._write_http_bytes(response_body)
            return
        if clean_path=="/mcp":
            self.send_response(405)
            self.send_header('allow', 'POST')
            self.send_header('content-length', '0')
            self.end_headers(content_type='application/json')
            return

        response_body = None
        response_code = 200
        content_type = 'application/json'
        content_encoding = None

        # Check if browser supports gzip
        accept_encoding = self.headers.get('Accept-Encoding', '')
        supports_gzip = 'gzip' in accept_encoding.lower()

        if clean_path!="/lcpp" and clean_path.startswith("/lcpp/"):
            clean_path = clean_path[5:] #adapt lcpp paths to the root

        if clean_path.startswith('/sdcpp/v1/') and not self.secure_endpoint():
            return

        if clean_path == '/sdcpp/v1/capabilities':
            response_body = json.dumps(sdcpp_capabilities()).encode()

        elif clean_path == '/sdcpp/v1/model-files':
            status = sdcpp_model_status()
            model_name = imageName if autoswapmode and imageName is not None else friendlysdmodelname
            files = ([{'id': 'koboldcpp-current', 'name': os.path.basename(model_name),
                       'category': 'checkpoints', 'root': '', 'relative_path': 'koboldcpp-current'}]
                     if status['state'] == 'ready' else [])
            response_body = json.dumps({'files': files, 'errors': []}).encode()

        elif clean_path == '/sdcpp/v1/recipes':
            response_body = json.dumps({'recipes': [], 'errors': []}).encode()

        elif clean_path == '/sdcpp/v1/models/status':
            response_body = json.dumps(sdcpp_model_status()).encode()

        elif clean_path == '/sdcpp/v1/models':
            status = sdcpp_model_status()
            model_name = imageName if autoswapmode and imageName is not None else friendlysdmodelname
            data = ([{'id': 'koboldcpp-current', 'name': os.path.basename(model_name),
                      'object': 'model', 'created': int(time.time()), 'owned_by': 'koboldcpp',
                      'status': {'value': 'loaded'}, 'permission': [], 'root': 'koboldcpp'}]
                    if status['state'] == 'ready' else [])
            response_body = json.dumps({'object': 'list', 'data': data}).encode()

        elif re.fullmatch(r'/sdcpp/v1/jobs/[^/]+', clean_path):
            job_id = clean_path.rsplit('/', 1)[-1]
            job = sdcpp_get_job(job_id)
            if job is None:
                response_code = 404
                response_body = json.dumps({'error': 'Job not found', 'code': 'job_not_found'}).encode()
            else:
                response_body = json.dumps(job).encode()

        elif clean_path in [""]: # the root url is lite
            content_type = 'text/html'
            if supports_gzip and embedded_kailite_gz is not None:
                response_body = embedded_kailite_gz
                content_encoding = 'gzip'
            elif embedded_kailite is not None:
                response_body = embedded_kailite
            else:
                response_body = (f"Embedded KoboldAI Lite is not found.<br>You will have to connect via the main KoboldAI client, or <a href='https://lite.koboldai.net?local=1&port={self.port}'>use this URL</a> to connect.").encode()


        elif clean_path in ["/noscript","noscript"]: #noscript webui
            if password:
                response_code = 403
                content_type = 'text/plain'
                response_body = b"NoScript mode is disabled when an API key is required."
            else:
                self.noscript_webui()
                return

        elif clean_path.endswith(('/manifest.json')):
            response_body = (json.dumps({"name":"KoboldAI Lite","short_name":"KoboldAI Lite","description":"Progressive Web App for KoboldAI Lite","start_url":"./","scope":".","display":"standalone","background_color":"#303030","theme_color":"#337ab7","orientation":"portrait-primary","icons":[{"src":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAJYAAACWCAMAAAAL34HQAAAAAXNSR0IB2cksfwAAAAlwSFlzAAALEwAACxMBAJqcGAAAAJZQTFRFAAAA+3F0nlRTBAMD+9Oq9HR2DwoKHBIT+Pj3s1dY5WttlUtL8MOhMhsaSygngENC8YB+ZjY1JyEmOTI3AAAA0l5gzUlKTENIdG3SAgEBAQEAAgIBAQAAAQEBraup8KCWY1tarZqQ3tvdamOriYaG3nR0kGRf1ayUdWxto3909WRovby9x673UEp1x4R9lIfPs57jv6znVipSqwAAADJ0Uk5TAP///f////7///////7+/v/+//8G/////35O1yCv///////////+///////////////GhbwlAAAU9klEQVR4nO2ca3ejug6GT6Dg4R5wCW1zgzTckkna/v8/d17JQEhCLjNN96fRWjO7003MY1mWJdnO//73T/7JP/knD5Xn2VzX9enr7PnKQ2/zqa7PZ/8V0+x1Ti8krvkVrhk/NJ3O5/PXn2Z7nr29KiYv9IWuX37h7HVq+qGu8F/frqn1+1Cvrxg9M/KE7juOb+rTC+97Zqog1IXve3hs/np9wL8F9fYKRZnCD4LQ80Jr4pO6ht4GKh3gofDCQgt8YdKAv739xFg2UJ4fBlq913wvmEzEBbMnKs8JPL/Y15oT+h6B0bMPp3ruNOU4jpXnhfScWBOD7yIq0wJVneeW4wSQUJCRPZwLtgJNJSGoNIiV74PIn8TBIBeeFdrEk8U+t+hpkIVsY/qDJyVRiaij0hyMTiLCzSTwdHIBx4JnAzvwgv1+r6nHgzAMPTWQj7T8N+jK9EIeQX6PZu2LyIs3EzU6JyJCOyfDygut0VZAhm/Cp0zfHoml64kQxEVkPIxW4QvLJi78DxYfAwXBv8PYiEVS75shBJYDZYnQgm5fH4plLtKo4eKBtCwtFI69wTiGpEPIZDJhhDC0RrYDLEVFH4DJQ9nx5PFY5bKgDve4QjOwR5tBGdmBGYC80NqJaHrow+Thg2hmy6Xl66YM6EXggrYIyzBGQ2IHgrD4WTgwXY80wyCsRypLYY3zOFCGryz/CpYBrFCZlcM+K7RyKPYHsOrl2DBszRfCbyw/NB3COhfC0kQCkyIouHhfi/HLTez8DNZolMN5i8j3Q6B5whoeQWAZsQc3B0E3vMDK6cENed+fwSKFof/Ck74v/PwyluGLKCJv4YWa3ajw8VhTsyrH3PjIyAFG7/MDYzTMRc8FHju0UMsZ6Wew5nqqsLjjhu1gFGHFlyyehlvDEDo2f+LHsKaMNVLa4XfkeT4eqXcOYtEDRsvNfz3atp5BpQf52Oi9daT0dkXUiBvGeLl0WZbj4YDjb6koqIHjGfMrIOOG5zqWeoKZnlhct0wfx0VUWGUVUdPve7HGywap4dpjAbuRx90pFGp5xf7QaWq/Gc9bWMa4TwUstywuJgB/RgXfENVHrTNXO0hXNWaMTz4GqZEwfZtrhkjLO6N6emrN/zrWeHnaHUjGXN+iIrvysnMqGsbblnWOpQzsu1ygMgepnp6Wd2ENdYi5vjMfSVfndtVgjf8Si7hq+R0ueNGoGKZ6gnO8STWMRWC1/0c50OytL1eoSF2jmx5iPPxROL4CUf3Ru64VT56p8tHIdAovWnUOuv3hMVjwX0JvylFKrtSknmf8oGlSokl/grJpJMuyksjcg6W53cp9F1bXP/4ZTTrqTUquFgJAZfoBJVYIios0DPdP6FbCqR/Fc7Vb+n72V1hlVaOL+yJNZJLgZ1ofQ6coCpXHhebllIhcJ6isOI4ncV6S1In00BeT9Wx6abb2/EZhf4Ll7kNZlzWFtaYpTETdYVDzC5Y23hVPHORGl6xrNseS7Fg2clKb1lg3S6VK5c02iU/WacvF6/WdWGUo0rriOpfOI0a1n2JPVrGktDJ2sFLOh9XFpbJAi8l/20RVJ2hHyCRNoXqhWpNVEvn1Aes6l8KieCYp0kj1MIJQYybSbuKiYDe3Qqhr2GMgMDYDzYo5tFyCysPoRcl6QbJOo4YrTQTb1/1YTJUIUjraS6uq7SUGVq1iRuwgmRxUFy00vkZYI8bKqHciBVKWrSGpUCMALi9gD3EnFvoXZXgr9IT21pjUqpcAI7fIjoYqUuagujCGwrGANWJtZZIYSFcYNtHYPE9l4ipbrDtsK5NRRbqKMIxmJGkmkvobfdHiymE+1u+hIj7GMCqgLZvetdyn0HgSRRJIrcE3YiapCN27sdzUS1JqQ5AZ0LTGZJQVuNgm9ktOxO2Aal8D+cfrFBagaXFOMRQtDrq5TqITJDUfZSIQVtyJVfsyPZ7PbPipsgqRqADciMPBIhN5h6A1rXEdUhupNJvJo7P6o6byF6WiKu+0LTeVUg71Lam4dVHnRDWyHS4VnloXRVYOjyE1FzCA0hUmjwTUbrerdolo1CWzO2diBiqzUXKa7iRMPeJ5KCQ3b/qxwc3EtP0wP8UiV6phDG3yI7HfKRyealFF0e795eXl4/Njp7hSsb4TK41IWeQadh9fX2hAkk+Wh4qrqXHZZ2THVB4+MfpnBMeBFiCBz3M7P9RphcRcTEQCqJf394+vD27QTEVaLu8IA59cP6FPmET1+fn79+/P90hki3Vy4Apj1dBmEtIKdKQvxFZwWoEfhj6km3xmgrlcRZJ09bKLkq/fHzwknkTecU90WotEsnmihXf5xVwmnGGWduMhgngMMTYbhxbs2dkY1oUn2jhDUZE3bZX1Ik2Z/f69pjEx06i4R1tu4El2yzvqlViTvj4iGoEsbScn/AXXqYOJE9GGQh8Ly2Gxz6nYd+SheOWR0Y7HMNKjCr2tIp6kxf52kjF2fZ7NJkzzPYGd8jDCMBdH+uJ3+U5MozifH2PBWMaGbQUHa9cVVdaMIbBMjOLvj5RdfRHfTvbHpVdF3RBCaR88iqLidpO+I/Mx22KEhq+vp1iuixGmmlozipFapSuBvn58fABLj6jdNX4Q1T6/neyP3YqwWNs0h82PLx5F1d+D3ZteaMHTxwGwjtZrZBPkIcEFMNo2wtzhPm1h8buXj9Vq9blDmPOu1GXq63LMWNez6icXKjElfMvLjjr7zqOYyPV2uyUu7r/wfK5jsoc4NnmqyiQcZoyMcY6h9LCg4rPb1aoij/MLspBQEtr9omU2ze7D8llZn1+fO9FifaVy8evXyt1u15LsPYTnGimqs4iealjS5fCHKnl7KGr1iyWFaX3iv6sFjDahdrdQl6zvwYKDQCjEvVpVHVZFWPSrbVZVNHXo2RgdOPfyMwQ2cACuSkuNZbnY/jpgfXx+QWsmz6UVAPGTcxdWgMhdKXtFJslYK4zBr4YLlr/nAM/i7cbzQPCZudal4hofY8E4vthmI8L6tcKsD+07TL7EvKZerVYLDm/f+eOdAKvcU6pia545nb8N5Yq0G4+Qq+TFbryvj7FefvexECxhzbjDQUSMBW2/cxhxggW9l3mzHEJVl08J6F5B/gtKTfu2BbejtCVVu1tp+tYdWHtyceS0Pl6SIaztOsuNTYw1eHqJqjF8rCrE5UTrPtb7+yeFbWTy/OtURBpee8O2DAtLC3189/GxI/9EttXHWic1sMgxXC8QIkYNuJTseGmDRX6rxWIHodQlgttYdkA73Nyrj7TF6qlrVXkFYYnzKXiGlZLNjx0RfTU9Yif9/kKJnuCp9PvXCrB3YMWhXiU7hbUzG6we1yLxNGO0QU59EwuDSG9zTNGM4lZyDPie8uIDL//58S63iyQwjFslrtgX6zThT7+rxQcfxkKWNWRrz7dGjDW9CwsRv2kmzYcbLMSVHAKg4Z3Yrmrt1jYGaStdpFLFHztKx7C00vJYqVm+ShGo58Dyb2IhdcPKaFG6KRoXofpLXPL98xNU7xLEJe183cCyrWxRSRWtvSdN6I1QpBkHrGaY0PlmchNrrstsObbo5ACWY/XpLGma21EowR1f//rlGrexDKxhaxm9v3QfV3rbtpMJ1oqI5h6sZL8cI3jWHKHLVtdqGMlC3mm2k7J+LUeGcTPiGiMESSOlrlbeo2aOrxLT9HzPn9yLxQkSls5afX4tlX3whMQQygxtLlkdt9RVLrDCR7s+1U4s2imu+zWiFcsK78DKEElR+u0g5MraBqK01dcOoTh+1Wz7dFZ/2D4/HsVydcwFE6saZSGqCegjd9kWtGVvNgbNRUp8mqUrgVtkkUjR0CxvxbY7hobNEsf0t9psbTHzcstcnXlK2VKlCC4C8kV3Yfm1HU8myHEF1bcSZfarLdVtIBGiw9Vqnaax2sK0LTq84vclDMPAQXrOfOOiyjh8QBYLiaKk9YaVYHu378WyYmsyAZXkqD5K1xnC1NV2XaVJktK/KClO8xFiby1oT7L1SsZU6PNAR1XYzbjwqSPbNZUU8afiAID+HQEK/XHiOL7tTue6pxFW4PuFsadyBRVFkrSq67qq0opKeZHwgn0eW07IaaVoTiOxqLNJgtNNzw8dqw4FlY0W2XpdrdEnzi2gepMOKCGg8amufZeXj6kkHThIuOBWvX42ZypVIPi2+f8QE96tjpqRFEVBR5BCUiIVxujoC37Egi2VZUZRU5tC12rDsEKfyt/3YKXxZjKxoLERnxHwOiYlPnLz3OIqheklaaFdECdNVL3CD6Aws9exJi/kGgyV5e/DCgiLZYPVI6CqDw0VOhwGRY3U27aolG1GSeBcYtLaU25ScK1b46M2B61HYUFlLZpcbMd3BDZhHCsqmkyx09V8hE9nZQysvzQTyKSvQ7WnAj06xTSJY0sL2+mh8tXRRr2IC1vXj0fzacNGWRNKItCaow4gYWIRJx3yA+E9TC2YLwQdtIFDx9SLInIi3MNmVLgOeJnrefZGhRvLiLtBVP678ZLkHbXAA1R4N1QHBk8Aj2LRuTzL4g4a3XswQS5uRTVng8kUW3VtNt36YvAOT65FYgDKGpTeA0XgYebl/RNe1G47KhOH0/xBdVHaowszhPsebVptbbr1mLKhmJJRGZzwqDWn1adSKi9FfTQMPbh6mSWtby0V5lgA83qbDQwkUemOz1g0R2yKIiZxt+jyKml6QZ8pjg8Hb46XaKxLEPjc7vHU95w2QOPxizuszWZDZyyn0/P9ApgVHHzut5XMUaO0uNMXsjkv6caPiqx5t1afHsI7xBQNGf7CnLTaQ3vsGajbBIUPsLoG7gXQbrA/sQ3f7x2s467wGyiXcMKwdZ4wWfskirkU13dgZPp5c/5L8YzU6VC0PjZIXULQ3vCRwmjfVYP75FSklbivLcPC0nKAGmQ4sPT/ATtrwLpDe5u2w+oJWMImxFwS59VAnzQce31twWzjTfdZdZqboY4Q7CE5wjaMhstqueBIDy2rblieFyLEO62dBlQJ1Ly+bZHHOmna4qnQqKMJ/njOdRKztHStnSmPpcXtL+yTvmGqh54PA5tOj7FSiuED0cfqf05ZSBPcNcxx3zedCXvNvPVRtrL8gxp7r1HxLNIt/7QAPqX8cDn2zWDYbIxY61PdZOrYYrsda24hHmpeYdl0z+Vkd2U+FZW7HHumMzyjqLOW1Q7KvVCss/zoM0NVMYU1ov2vE1fPRyWXe0FVqwvKsuLWYO+F4mMO3cAZNk2armvnWJZ/vhVF6bRbmGE8hEWW8edUnHtgAeVxNBoXZg28QP1mow1kGq80iurw9ABWjmWmXWfUlHS6g/MXxKFoGQG2w1unzXpASdsFrM1gmQujmJTCtAbrCv1FpfFBIWUT8nIsSLccENJytGF1VYGhFLfFmoQDh6dmtIOuC2u4fNxrSs10WuEomO4t3ScjSGmgp8INK+43Ndy6wVWu85iLdoX15Pr+Eh9nbhy2E/q06+8Pc1EgLHzZUA8dYO97bcZCzDU/o+IQQucthaMY4Ky1ztxDjzadeSt5AMtDaoGQ0TnFOlQIjpVlTyiiP8d6fnvV9WzZj5+GogK7w0JkR7mgP4hV0GaWaFVp2VfbJGGDHzzN8gYsd3mEda76AxamGiX33qDRO5TvHBKR4RWtx7ghZV04+6Pr63LZFYiGJ03fZwVkXRewfK8f8x9hdSYyHrdv2Uyci3dt4CMkbfn05ZTLOPKkBdzEsG1Bl/182+rHC82yOh4v23cZV5TFB7hq92nZl1Mu49618FiGsPpvsR39yik8qCsjrPG+xnIWpLQtZfwMlpEHVCyo93s6imddThRZXWYkm1IQSXXG9QAsRcXJHdXxSKisffkkpbou3Qn8fuWenMb9S6z4dH7bdEjxznOnsPpXugbdCE2BurtK0Djjv8fqT25F1b7ola5eXy3ZzN7eDikR1iOytYPL+A5WP4s0EFr1LmU8z2Z/cu6a8n+ZHU3Hv8Zqo22uQtOJp29cyaA54JfL3iH0B2DRToR56ZTpH3BlT4f5+C3bitXhUUX1ndsYz90xhNbC/h4LZu7RhbLvU7VcVV1oew6a/w6LSn88+Twnt5jqu1eQ+EsBIhl5YZH/LRalFUxFX4wQPoLqf009TqfqPhVcTrDUhdtOgsMN514SAh+fI9KJ1Hm8q0cL/pDLjCJwUfGkufvbiN/sC7Sle+F5fkPX7ADR/g8F6jAFN5MP/UIBii0SydWcWPOF2b8VcPSPA1533JiKzPlE6HQnwBGPGcBGnunaZJZ6voZ5RCfxRbcvgemQsZR0MyKri7SpvUdJVVUJ1/PDQIiifHpyA/HgO/tzs9qWqaCv8qBNMxY6jJfSHQ0WdRPLdcuyoKwn5W2nNagoUvBqvtXx8JvCwFo9ZSneIfkg5GKx3WZCF/XQxZQ6MelUIm1w6qKqpJc0FxK0x1/JXaPlskjSdSLpHNwK7xRYmQZvzNQ+sOiQ1tb0yrIumvtebv14LNXhvftUeOmCz7lsTb0YxnILYNF+5gLZweFCjbuPHn85vm29EFKdodpy6D8omeBt1tVaT34Ya9GNkGxOfSzAegnL4+Nfq1Sv+ljlD2K5qeDzFVCFNzyGMMJE0PGerTzS549iPdURHyfZpmYwqCzMhm1hkka3QvTBXTe6lAz+NVa56lSh1LWQglRR1uRQy7JxWvCo6/V2tTCTLfRppsc3hf3HfpcTsPCWtvXaoyHKoAoXVJJvo6RKkoQOO1TbVYRHFkmUPR1hye9FpQNYi9VBXYUpF9vK9F11AbKfWNENQiRy20okGf4cX2AupflgLORm2w7M9c0klV7huntJ3xc1nx5kTrulmKsSa448UhYUO3yX5++xKK/lwzXNG3zEBrIkKqqVPfdFXU5drOkOVHMhkbuSJfqjvyaMj6SaQq6/yBspsxfJUznc/WcsCnKxlknZ0xTdGXrMvfgjLiTcdPahgrEzV11nZXIh1KQEIKG1uoWqFNTg6eBvCoPRbZ31glwT3e+7lMJwYpJirWY7rwFFO6s/9c1g6hvUWGWLLa3HV84hz2FZ25WbZQXf+LpwjvpB8tx8tRsC86ySp3cBzrjwDB0doun50986NyN30HioaylMV5T6D5hInp9ns7fpLarmBMOczPwnvwbvjOzWt+7N3t5eZ7P/Dqp9662hAdd/QvJP/skfyP8BnWh46M1E/qoAAAAASUVORK5CYII=","type":"image/png","sizes":"150x150"}]}).encode())

        elif clean_path.endswith(('/api/v1/model', '/api/latest/model')):
            auth_ok = header_password_matches(self.headers, password, args.adminpassword)
            modelNameToReturn = friendlymodelname
            if autoswapmode and textName is not None:
                modelNameToReturn = textName
            response_body = (json.dumps({'result': (modelNameToReturn if auth_ok else "koboldcpp/protected-model") }).encode())

        elif clean_path.endswith(('/api/v1/config/max_length', '/api/latest/config/max_length')):
            response_body = (json.dumps({"value": maxhordelen}).encode())

        elif clean_path.endswith(('/api/v1/config/max_context_length', '/api/latest/config/max_context_length')):
            response_body = (json.dumps({"value": min(maxctx,(maxctx if maxhordectx==0 else maxhordectx))}).encode())

        elif clean_path.endswith(('/api/v1/config/soft_prompt', '/api/latest/config/soft_prompt')):
            response_body = (json.dumps({"value":""}).encode())

        elif clean_path.endswith(('/api/v1/config/soft_prompts_list', '/api/latest/config/soft_prompts_list')):
            response_body = (json.dumps({"values": []}).encode())

        elif clean_path.endswith(('/api/v1/info/version', '/api/latest/info/version')):
            response_body = (json.dumps({"result":"1.2.5"}).encode())

        elif clean_path.endswith(('/api/extra/true_max_context_length')): #do not advertise this to horde
            response_body = (json.dumps({"value": maxctx}).encode())

        elif clean_path.endswith(('/api/extra/version')):
            caps = get_capabilities()
            response_body = (json.dumps(caps).encode())

        elif clean_path.endswith(('/api/admin/list_options')):  # used by admin to get info about a kcpp instance
            opts = []
            if args.admin and args.admindir and os.path.exists(args.admindir) and header_password_matches(self.headers, args.adminpassword):
                opts = get_current_admindir_list()
            response_body = (json.dumps(opts).encode())

        elif clean_path.endswith(('/api/extra/perf')):
            lastp = handle.get_last_process_time()
            laste = handle.get_last_eval_time()
            lastc = handle.get_last_token_count()
            lastic = handle.get_last_input_count()
            totalgens = handle.get_total_gens()
            totalimggens = handle.get_total_img_gens()
            totalttsgens = handle.get_total_tts_gens()
            totaltranscribegens = handle.get_total_transcribe_gens()
            stopreason = handle.get_last_stop_reason()
            lastseed = handle.get_last_seed()
            lastdraftsuccess = handle.get_last_draft_success()
            lastdraftfailed = handle.get_last_draft_failed()
            t_pp = float(lastp)*float(lastic)*0.001
            t_gen = float(laste)*float(lastc)*0.001
            s_pp = float(lastic)/t_pp if t_pp>0 else 0
            s_gen = float(lastc)/t_gen if t_gen>0 else 0
            uptime = time.time() - start_time
            idletime = time.time() - last_req_time
            is_quiet = True if (args.quiet and args.debugmode != 1) else False
            response_body = json.dumps(
                {
                    "last_process": lastp,
                    "last_eval": laste,
                    "last_token_count": lastc,
                    "last_input_count": lastic,
                    "last_process_time": t_pp,
                    "last_eval_time": t_gen,
                    "last_process_speed": s_pp,
                    "last_eval_speed": s_gen,
                    "last_seed": lastseed,
                    "last_draft_success": lastdraftsuccess,
                    "last_draft_failed": lastdraftfailed,
                    "total_gens": totalgens,
                    "stop_reason": stopreason,
                    "total_img_gens": totalimggens,
                    "total_tts_gens": totalttsgens,
                    "total_transcribe_gens": totaltranscribegens,
                    "queue": requestsinqueue,
                    "idle": (0 if (modelbusy.locked() or batched_request_runner_count>0) else 1),
                    "hordeexitcounter": exitcounter,
                    "uptime": uptime,
                    "idletime": idletime,
                    "quiet": is_quiet,
                }
            ).encode()

        elif clean_path.endswith('/api/extra/generate/check'):
            if not self.secure_endpoint():
                return
            pendtxtStr = ""
            if requestsinqueue==0 and totalgens>0 and currentusergenkey=="":
                pendtxt = handle.get_pending_output()
                pendtxtStr = ctypes.string_at(pendtxt).decode("UTF-8","ignore")
            response_body = (json.dumps({"results": [{"text": pendtxtStr}]}).encode())

        elif clean_path.endswith('/api/extra/last_logprobs'):
            if not self.secure_endpoint():
                return
            logprobsdict = None
            if requestsinqueue==0 and totalgens>0 and currentusergenkey=="":
                lastlogprobs = handle.last_logprobs()
                logprobsdict = parse_last_logprobs(lastlogprobs)
            response_body = (json.dumps({"logprobs":logprobsdict}).encode())

        elif clean_path.endswith('/v1/models') or clean_path=='/models':
            modelNameToReturn = friendlymodelname
            if autoswapmode and textName is not None:
                modelNameToReturn = textName

            mlist = [{"id":modelNameToReturn,"object":"model","created":int(time.time()),"owned_by":"koboldcpp","status":{"value":"loaded"},"permission":[],"root":"koboldcpp"}]
            if args.routermode and self.headers.get("X-KoboldCpp-Background-Worker") != "beavernet":
                alist = get_current_admindir_list()
                for itm in alist:
                    mlist.append({"id":itm,"object":"model","created":int(time.time()),"owned_by":"koboldcpp","status":{"value":"loaded"},"permission":[],"root":"koboldcpp"})
            response_body = (json.dumps({"object":"list","data":mlist}).encode())

        elif clean_path.endswith('/sdapi/v1/loras'):
            response_body = (json.dumps(mk_sdapi_lora_list(imglora_bypath))).encode()

        elif clean_path.endswith('/sdapi/v1/upscalers'):
            if args.sdupscaler:
                response_body = (json.dumps([{"name":"ESRGAN_4x","model_name":"ESRGAN_4x","model_path":"upscaler_model.gguf","model_url":None,"scale":4}]).encode())
            else:
                response_body = (json.dumps([]).encode())

        elif clean_path.endswith('/sdapi/v1/sd-models'):
            if autoswapmode and imageName is not None:
                response_body = (json.dumps([{"title":imageName,"model_name":imageName,"hash":"8888888888","sha256":"8888888888888888888888888888888888888888888888888888888888888888","filename":imageName,"config": None}]).encode())
            elif friendlysdmodelname=="inactive" or fullsdmodelpath=="":
                response_body = (json.dumps([]).encode())
            else:
                response_body = (json.dumps([{"title":friendlysdmodelname,"model_name":friendlysdmodelname,"hash":"8888888888","sha256":"8888888888888888888888888888888888888888888888888888888888888888","filename":fullsdmodelpath,"config": None}]).encode())
        elif clean_path.endswith('/sdapi/v1/options'):
            modelNameToReturn = friendlysdmodelname
            if autoswapmode and imageName is not None:
                modelNameToReturn = imageName
            response_body = (json.dumps({"samples_format":"png","sd_model_checkpoint":modelNameToReturn}).encode())
        elif clean_path.endswith('/sdapi/v1/samplers'):
            if (friendlysdmodelname=="inactive" or fullsdmodelpath=="") and not(autoswapmode and imageName is not None):
                response_body = (json.dumps([]).encode())
            else:
                response_body = (json.dumps(sd_sdapi_samplers()).encode())
        elif clean_path.endswith('/sdapi/v1/schedulers'):
            if (friendlysdmodelname=="inactive" or fullsdmodelpath=="") and not(autoswapmode and imageName is not None):
                response_body = (json.dumps([]).encode())
            else:
                schedulers = list(cached_sd_info.get('available_schedulers', []))
                schedulers.extend(cached_sd_custom_sigmas.keys())
                response_body = (json.dumps([{"name":name,"label":name} for name in schedulers]).encode())
        elif clean_path.endswith('/sdapi/v1/latent-upscale-modes'):
           response_body = (json.dumps([]).encode())

        #vits compatible
        elif clean_path=='/voice/check':
            response_body = (json.dumps({"id":4,"lang":["en"],"name":"KoboldCppTTS","status":"success"}).encode())
        elif clean_path=='/voice/speakers':
            response_body = (json.dumps({"VITS":[{"id":4,"lang":["en"],"name":"KoboldCppTTS"}]}).encode())
        elif clean_path=='/voice/vits':
            parsed_url = urllib.parse.urlparse(self.path)
            parsed_dict = urllib.parse.parse_qs(parsed_url.query)
            prompt = str(parsed_dict['text'][0]) if 'text' in parsed_dict else ""
            if prompt:
                epurl = get_my_epurl()
                content_type = 'audio/wav'
                response_body = make_url_request(f'{epurl}/api/extra/tts', {"input": prompt})
            pass

        elif clean_path.endswith('/speakers_list') or clean_path.endswith('/api/extra/speakers_list'): #xtts compatible
            response_body = (json.dumps(voicelist).encode()) #some random voices for them to enjoy
        elif clean_path.endswith('/speakers'): #xtts compatible
            tmplist = []
            for itm in voicelist:
                tmplist.append({"name":itm,"voice_id":itm,"preview_url":""})
            response_body = (json.dumps(tmplist).encode()) #some random voices for them to enjoy
        elif clean_path.endswith('/v1/audio/voices') or clean_path=='/audio/voices':
            response_body = (json.dumps({"status":"ok","voices":voicelist}).encode()) #some random voices for them to enjoy
        elif clean_path.endswith('/get_tts_settings'): #xtts compatible
            response_body = (json.dumps({"temperature":0.7,"speed":1,"length_penalty":1,"repetition_penalty":1,"top_p":1,"top_k":4,"enable_text_splitting":True,"stream_chunk_size":100}).encode()) #some random voices for them to enjoy

        elif clean_path.endswith('/api/tags') or clean_path.endswith('/api/ps'): #ollama compatible
            modelNameToReturn = friendlymodelname
            if autoswapmode and textName is not None:
                modelNameToReturn = textName
            response_body = (json.dumps({"models":[{"name":f"{modelNameToReturn}","model":f"{modelNameToReturn}:latest","modified_at":"2024-07-19T15:26:55.6122841+08:00","expires_at": "2055-06-04T19:06:25.5433636+08:00","size":394998579,"size_vram":394998579,"digest":"b5dc5e784f2a3ee1582373093acf69a2f4e2ac1710b253a001712b86a61f88bb","details":{"parent_model":"","format":"gguf","family":"koboldcpp","families":["koboldcpp"],"parameter_size":"128M","quantization_level":"Q4_0"}},{"name":modelNameToReturn,"model":modelNameToReturn,"modified_at":"2025-01-01T01:00:00.0000000+00:00","expires_at": "2069-01-01T01:00:00.0000000+00:00","size":394998579,"size_vram":394998579,"digest":"b5dc5e784f2a3ee1582373093acf69a2f4e2ac1710b253a001712b86a61f88bb","details":{"parent_model":"","format":"gguf","family":"koboldcpp","families":["koboldcpp"],"parameter_size":"128M","quantization_level":"Q4_0"}}]}).encode())
        elif clean_path.endswith('/api/version'): #ollama compatible, NOT the kcpp version
            response_body = (json.dumps({"version":"0.7.0"}).encode())
        elif clean_path=='/ping':
            response_body = (json.dumps({"status": "healthy"}).encode())

        #comfyui compatible
        elif (
            clean_path in ('/system_stats', '/object_info', '/api/models/loras', '/models/loras',
                           '/view', '/view.png', '/api/view', '/history', '/api/history', '/ws')
            or clean_path.endswith('/models/checkpoints')
            or clean_path.startswith(('/view_image', '/api/history/', '/history/'))
        ) and not self.secure_endpoint():
            return
        elif clean_path=='/system_stats':
            response_body = (json.dumps({"system":{"os":"posix","ram_total":12345678900,"ram_free":12345678900,"comfyui_version":"v0.3.4-3-g7126ecf","python_version":"3.10.12","pytorch_version":"2.5.1","embedded_python":False,"argv":[]},"devices":[{"name":"koboldcpp","type":"cuda","index":0,"vram_total":12345678900,"vram_free":12345678900,"torch_vram_total":12345678900,"torch_vram_free":12345678900}]}).encode())
        elif clean_path=='/object_info':
            modelNameToReturn = friendlysdmodelname
            if autoswapmode and imageName is not None:
                modelNameToReturn = imageName
            response_body = (json.dumps({"KSampler":{"input":{"required":{"model":["MODEL",{"tooltip":""}],"seed":["INT",{"default":0,"min":0,"max":512,"tooltip":""}],"steps":["INT",{"default":20,"min":1,"max":512,"tooltip":""}],"cfg":["FLOAT",{"default":8.0,"min":0.0,"max":100.0,"step":0.1,"round":0.01,"tooltip":"512"}],"sampler_name":[["euler"],{"tooltip":""}],"scheduler":[["normal"],{"tooltip":""}],"positive":["CONDITIONING",{"tooltip":""}],"negative":["CONDITIONING",{"tooltip":""}],"latent_image":["LATENT",{"tooltip":""}],"denoise":["FLOAT",{"default":1.0,"min":0.0,"max":1.0,"step":0.01,"tooltip":""}]}},"input_order":{"required":["model","seed","steps","cfg","sampler_name","scheduler","positive","negative","latent_image","denoise"]},"output":["LATENT"],"output_is_list":[False],"output_name":["LATENT"],"name":"KSampler","display_name":"KSampler","description":"KSampler","python_module":"nodes","category":"sampling","output_node":False,"output_tooltips":[""]},"CheckpointLoaderSimple":{"input":{"required":{"ckpt_name":[[modelNameToReturn],{"tooltip":""}]}},"input_order":{"required":["ckpt_name"]},"output":["MODEL","CLIP","VAE"],"output_is_list":[False,False,False],"output_name":["MODEL","CLIP","VAE"],"name":"CheckpointLoaderSimple","display_name":"Load","description":"","python_module":"nodes","category":"loaders","output_node":False,"output_tooltips":["","",""]},"CLIPTextEncode":{"input":{"required":{"text":["STRING",{"multiline":True,"dynamicPrompts":True,"tooltip":""}],"clip":["CLIP",{"tooltip":""}]}},"input_order":{"required":["text","clip"]},"output":["CONDITIONING"],"output_is_list":[False],"output_name":["CONDITIONING"],"name":"CLIPTextEncode","display_name":"CLIP","description":"","python_module":"nodes","category":"conditioning","output_node":False,"output_tooltips":[""]},"CLIPSetLastLayer":{"input":{"required":{"clip":["CLIP"],"stop_at_clip_layer":["INT",{"default":-1,"min":-24,"max":-1,"step":1}]}},"input_order":{"required":["clip","stop_at_clip_layer"]},"output":["CLIP"],"output_is_list":[False],"output_name":["CLIP"],"name":"CLIPSetLastLayer","display_name":"CLIPSLL","description":"","python_module":"nodes","category":"conditioning","output_node":False},"VAEDecode":{"input":{"required":{"samples":["LATENT",{"tooltip":""}],"vae":["VAE",{"tooltip":""}]}},"input_order":{"required":["samples","vae"]},"output":["IMAGE"],"output_is_list":[False],"output_name":["IMAGE"],"name":"VAEDecode","display_name":"VAE","description":"","python_module":"nodes","category":"latent","output_node":False,"output_tooltips":[""]},"VAEEncode":{"input":{"required":{"pixels":["IMAGE"],"vae":["VAE"]}},"input_order":{"required":["pixels","vae"]},"output":["LATENT"],"output_is_list":[False],"output_name":["LATENT"],"name":"VAEEncode","display_name":"VAE","description":"","python_module":"nodes","category":"latent","output_node":False},"VAEEncodeForInpaint":{"input":{"required":{"pixels":["IMAGE"],"vae":["VAE"],"mask":["MASK"],"grow_mask_by":["INT",{"default":6,"min":0,"max":64,"step":1}]}},"input_order":{"required":["pixels","vae","mask","grow_mask_by"]},"output":["LATENT"],"output_is_list":[False],"output_name":["LATENT"],"name":"VAEEncodeForInpaint","display_name":"VAE","description":"","python_module":"nodes","category":"latent/inpaint","output_node":False},"VAELoader":{"input":{"required":{"vae_name":[["kcpp_vae"]]}},"input_order":{"required":["vae_name"]},"output":["VAE"],"output_is_list":[False],"output_name":["VAE"],"name":"VAELoader","display_name":"Load VAE","description":"","python_module":"nodes","category":"loaders","output_node":False},"EmptyLatentImage":{"input":{"required":{"width":["INT",{"default":512,"min":16,"max":16384,"step":8,"tooltip":""}],"height":["INT",{"default":512,"min":16,"max":16384,"step":8,"tooltip":""}],"batch_size":["INT",{"default":1,"min":1,"max":1,"tooltip":""}]}},"input_order":{"required":["width","height","batch_size"]},"output":["LATENT"],"output_is_list":[False],"output_name":["LATENT"],"name":"EmptyLatentImage","display_name":"Empty Latent Image","description":"","python_module":"nodes","category":"latent","output_node":False,"output_tooltips":[""]}}).encode())
        elif clean_path.endswith('/api/models/checkpoints') or clean_path.endswith('/models/checkpoints'): #emulate comfyui, duplication is redundant but added for clarity
            if autoswapmode and imageName is not None:
                response_body = (json.dumps([imageName]).encode())
            elif friendlysdmodelname=="inactive" or fullsdmodelpath=="":
                response_body = (json.dumps([]).encode())
            else:
                response_body = (json.dumps([friendlysdmodelname]).encode())
        elif clean_path=='/api/models/loras' or clean_path=='/models/loras':
            response_body = (json.dumps([]).encode())
        elif clean_path=='/view' or clean_path=='/view.png' or clean_path=='/api/view' or clean_path.startswith('/view_image'): #emulate comfyui
            content_type = 'image/png'
            response_body = lastgeneratedcomfyimg
        elif clean_path.startswith('/sdapi/v1/recovery-status'):
            if not self.secure_endpoint():
                return
            parsed_url = urllib.parse.urlparse(self.path)
            parsed_dict = urllib.parse.parse_qs(parsed_url.query)
            genkey = parsed_dict.get('genkey', [''])[0]
            with image_recovery_lock:
                if genkey and genkey == currgenimgkey:
                    recovery_status = 'running'
                elif genkey and genkey == lastgeneratedcachedpayloadkey and lastgeneratedcachedpayload:
                    recovery_status = 'complete'
                else:
                    recovery_status = 'unknown'
            response_body = json.dumps({"status": recovery_status}).encode()
        elif clean_path.startswith('/sdapi/v1/get_last.json'):
            if not self.secure_endpoint():
                return
            parsed_url = urllib.parse.urlparse(self.path)
            parsed_dict = urllib.parse.parse_qs(parsed_url.query)
            genkey = parsed_dict.get('genkey', [''])[0]
            with image_recovery_lock:
                if genkey and genkey==lastgeneratedcachedpayloadkey and lastgeneratedcachedpayload:
                    response_body = lastgeneratedcachedpayload
                else:
                    response_body = None
        elif clean_path.startswith('/sdapi/v1/progress'):
            if not self.secure_endpoint():
                return
            parsed_url = urllib.parse.urlparse(self.path)
            parsed_dict = urllib.parse.parse_qs(parsed_url.query)
            genkey = parsed_dict.get('genkey', [''])[0]
            skip_current_image = parse_query_bool(parsed_dict, 'skip_current_image')
            # Only expose progress and previews for the requested active generation.
            with image_recovery_lock:
                auth = bool(genkey and genkey==currgenimgkey)
            info = build_a1111_progress_response('idle')
            if auth:
                active_info = a1111_progress_response(not skip_current_image)
                with image_recovery_lock:
                    still_active = genkey == currgenimgkey
                if still_active:
                    info = active_info
            response_body = json.dumps(info).encode()
        elif clean_path=='/history' or clean_path=='/api/history' or clean_path.startswith('/api/history/') or clean_path.startswith('/history/'): #emulate comfyui
            modelNameToReturn = friendlysdmodelname
            if autoswapmode and imageName is not None:
                modelNameToReturn = imageName
            imgdone = (False if lastgeneratedcomfyimg==b'' else True)
            response_body = (json.dumps({"12345678-0000-0000-0000-000000000001":{"prompt":[0,"12345678-0000-0000-0000-000000000001",{"3":{"class_type":"KSampler","inputs":{"cfg":5.0,"denoise":1.0,"latent_image":["5",0],"model":["4",0],"negative":["7",0],"positive":["6",0],"sampler_name":"euler","scheduler":"normal","seed":1,"steps":20}},"4":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":modelNameToReturn}},"5":{"class_type":"EmptyLatentImage","inputs":{"batch_size":1,"height":512,"width":512}},"6":{"class_type":"CLIPTextEncode","inputs":{"clip":["4",1],"text":"prompt"}},"7":{"class_type":"CLIPTextEncode","inputs":{"clip":["4",1],"text":""}},"8":{"class_type":"VAEDecode","inputs":{"samples":["3",0],"vae":["4",2]}},"9":{"class_type":"SaveImage","inputs":{"filename_prefix":"kliteimg","images":["8",0]}}},{},["9"]],"outputs":{"9":{"images":[{"filename":"kliteimg_00001_.png","subfolder":"","type":"output"}]}},"status":{"status_str":"success","completed":imgdone,"messages":[["execution_start",{"prompt_id":"12345678-0000-0000-0000-000000000001","timestamp":1}],["execution_cached",{"nodes":[],"prompt_id":"12345678-0000-0000-0000-000000000001","timestamp":1}],["execution_success",{"prompt_id":"12345678-0000-0000-0000-000000000001","timestamp":1}]]},"meta":{"9":{"node_id":"9","display_node":"9","parent_node":None,"real_node_id":"9"}}}}).encode())
        elif clean_path=='/ws' and ('Upgrade' in self.headers and self.headers['Upgrade'].lower() == 'websocket' and
            'Sec-WebSocket-Key' in self.headers):
            ws_key = self.headers['Sec-WebSocket-Key']
            ws_accept = base64.b64encode(hashlib.sha1((ws_key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest()).decode()
            self.protocol_version = "HTTP/1.1"
            self.send_response(101) #fake websocket response, Switching Protocols
            self.send_header('Upgrade', 'websocket')
            self.send_header('Connection', 'Upgrade')
            self.send_header('Sec-WebSocket-Accept', ws_accept)
            self.end_headers()
            try:
                # Send a dummy WebSocket text frame: empty string
                payload = json.dumps({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 0}}, "sid": "ffff000012345678ffff000012345678"}}).encode("utf-8")
                header = struct.pack("!BB", 0x81, len(payload))  # FIN + text frame, no mask
                self.connection.sendall(header + payload)
                time.sleep(0.1) #short delay before replying
                # Send close frame with status code 1000 (Normal Closure)
                close_payload = struct.pack("!H", 1000)
                close_frame = struct.pack("!BB", 0x88, len(close_payload)) + close_payload
                self.connection.sendall(close_frame)
                time.sleep(0.1) #short delay before replying
            except Exception as e:
                print(f"WebSocket send error: {e}")
            self.connection.close()
            return
        elif clean_path.endswith(('/.well-known/serviceinfo')):
            response_body = (json.dumps({"version":"0.2","software":{"name":"KoboldCpp","version":KcppVersion,"repository":"https://github.com/LostRuins/koboldcpp","homepage":"https://github.com/LostRuins/koboldcpp","logo":"https://raw.githubusercontent.com/LostRuins/koboldcpp/refs/heads/concedo/niko.ico"},"api":{"koboldai":{"name":"KoboldAI API","rel_url":"/api","documentation":"https://lite.koboldai.net/koboldcpp_api","version":KcppVersion},"openai":{"name":"OpenAI API","rel_url ":"/v1","documentation":"https://openai.com/documentation/api","version":KcppVersion}}}).encode())

        elif clean_path=="/props":
            modelNameToReturn = friendlymodelname
            if autoswapmode and textName is not None:
                modelNameToReturn = textName
            mmprojOverride = False
            if autoswapmode and mmprojName is not None:
                mmprojOverride = True
            props_obj = {
                "chat_template": cached_chat_template,
                "id": 0,
		        "id_task": -1,
                "total_slots": 1,
                "modalities": {
                    "vision": mmprojOverride or has_vision_support,
                    "audio": has_audio_support
                },
                "model_path": modelNameToReturn,
                "n_ctx": maxctx,
                "default_generation_settings": {
                    "n_ctx": maxctx,
                },
            }
            if args.routermode:
                props_obj["role"] = "router"
            response_body = (json.dumps(props_obj).encode())

        elif clean_path=="/slots":
            self.send_response(501)
            self.end_headers(content_type='application/json')
            self._write_http_bytes(json.dumps({"error":{"code":501,"message":"This server does not support slots endpoint.","type":"not_supported_error"}}).encode())
            return

        elif clean_path=="/api" or clean_path=="/docs":
            content_type = 'text/html'
            if supports_gzip and embedded_kcpp_docs_gz is not None:
                response_body = embedded_kcpp_docs_gz
                content_encoding = 'gzip'
            elif embedded_kcpp_docs is not None:
                response_body = embedded_kcpp_docs
            else:
                response_body = ("KoboldCpp API is running!\n\nAPI usage reference can be found at the wiki: https://github.com/LostRuins/koboldcpp/wiki").encode()

        elif clean_path=="/lcpp":
            content_type = 'text/html'
            if supports_gzip and embedded_lcpp_ui_gz is not None:
                response_body = embedded_lcpp_ui_gz
                content_encoding = 'gzip'
            else:
                response_body = ("Llama.cpp UI is not available. Please use the KoboldAI Lite UI instead.").encode()

        elif clean_path.startswith(("/sdui")):
            content_type = 'text/html'
            if supports_gzip and embedded_kcpp_sdui_gz is not None:
                response_body = embedded_kcpp_sdui_gz
                content_encoding = 'gzip'
            elif embedded_kcpp_sdui is not None:
                response_body = embedded_kcpp_sdui
            else:
                response_body = ("KoboldCpp API is running, but KCPP SDUI is not loaded").encode()

        elif clean_path.startswith(("/musicui")):
            content_type = 'text/html'
            if supports_gzip and embedded_musicui_gz is not None:
                response_body = embedded_musicui_gz
                content_encoding = 'gzip'
            elif embedded_musicui is not None:
                response_body = embedded_musicui
            else:
                response_body = ("KoboldCpp API is running, but KCPP MusicUI is not loaded").encode()

        elif clean_path=="/v1":
            content_type = 'text/html'
            response_body = ("KoboldCpp OpenAI compatible endpoint is running!<br>For usage reference, see <a href='https://platform.openai.com/docs/api-reference'>https://platform.openai.com/docs/api-reference</a><br>For other endpoints, see <a href='/api'>KoboldCpp API Documentation</a>").encode()

        elif clean_path=="/api/extra/preloadstory":
            if preloaded_story is None:
                response_body = (json.dumps({}).encode())
            else:
                response_body = preloaded_story
        elif clean_path.endswith(('/api')) or clean_path.endswith(('/api/v1')):
            self.send_response(302)
            self.send_header("location", "/api")
            self.end_headers(content_type='text/html')
            return None

        if response_body is None:
            self.send_response(404)
            self.end_headers(content_type='text/html')
            rp = f"Error: KoboldCpp HTTP Server is running, but this endpoint does not exist. Please check the URL and METHOD.<br><a href=\"/api\">[Read API documentation here]</a><br><br>Current path: {self.path}"
            self._write_http_bytes(rp.encode())
        else:
            self.send_response(response_code)
            self.send_header('content-length', str(len(response_body)))
            if content_encoding:
                self.send_header('Content-Encoding', content_encoding)
            self.end_headers(content_type=content_type)
            self._write_http_bytes(response_body)
        return

    def do_POST(self):
        global thinkformats
        early_generation_auth = False
        pre_registered_recovery_genkey = ""
        global modelbusy, batched_request_runner_count, requestsinqueue, currentusergenkey, totalgens, pendingabortkey, lastuploadedcomfyimg, lastgeneratedcomfyimg, lastgeneratedcachedpayload, lastgeneratedcachedpayloadkey, currgenimgkey, sdcpp_current_job, sdcpp_last_job, multiplayer_turn_major, multiplayer_turn_minor, multiplayer_story_data_compressed, multiplayer_dataformat, multiplayer_lastactive, net_save_slots, has_vision_support, savestate_limit, mcp_lock, savedata_obj
        global autoswapmode, textName, sttName, ttsName, embedName, musicName, imageName, mmprojName
        contlenstr = self.headers['content-length']
        content_length = 0
        body = None
        max_pl = int(args.maxrequestsize) if args.maxrequestsize else 32
        max_payload_size = 1024*1024*max_pl
        if contlenstr:
            content_length = int(contlenstr)
            if content_length > max_payload_size: #payload size limit
                self.send_response(500)
                self.end_headers(content_type='application/json')
                self._write_http_bytes(json.dumps({"detail": {
                "msg": f"Payload is too big. Max payload size is {max_pl}MB.",
                "type": "bad_input",
                }}).encode())
                return
            body = self.rfile.read(content_length)
        elif self.headers.get('transfer-encoding', '').lower()=="chunked":
            content_length = 0
            chunklimit = 0  # do not process more than 512 chunks, prevents bad actors
            body = b''
            try:
                while True:
                    chunklimit += 1
                    line = self.rfile.readline().strip()
                    if line:
                        chunk_length = max(0,int(line, 16))
                        content_length += chunk_length
                    if not line or chunklimit > 512 or content_length > (1024*1024*48): #48mb payload limit
                        self.send_response(500)
                        self.end_headers(content_type='application/json')
                        self._write_http_bytes(json.dumps({"detail": {
                        "msg": "Payload is too big. Max payload size is 48MB.",
                        "type": "bad_input",
                        }}).encode())
                        return
                    if chunk_length != 0:
                        chunk = self.rfile.read(chunk_length)
                        body += chunk
                    self.rfile.readline()
                    if chunk_length == 0:
                        break
            except Exception:
                self.send_response(500)
                self.end_headers(content_type='application/json')
                self._write_http_bytes(json.dumps({"detail": {
                "msg": "Failed to parse chunked request.",
                "type": "bad_input",
                }}).encode())
                return

        try:
            body = decode_request_body(body, self.headers.get('content-encoding', ''), max_payload_size)
        except RequestBodyTooLargeError:
            self.send_response(413)
            self.end_headers(content_type='application/json')
            self._write_http_bytes(json.dumps({"detail": {
            "msg": f"Decompressed payload is too big. Max payload size is {max_pl}MB.",
            "type": "bad_input",
            }}).encode())
            return
        except RequestBodyEncodingError as e:
            utfprint("Request Body Encoding Error: " + str(e))
            response_code = 415 if str(e).startswith("Unsupported Content-Encoding:") else 400
            self.send_response(response_code)
            self.end_headers(content_type='application/json')
            self._write_http_bytes(json.dumps({"detail": {
            "msg": str(e),
            "type": "bad_input",
            }}).encode())
            return

        self.path = self.path.rstrip('/')
        clean_path = self.path.split("?")[0] #for cases where we do not want query params
        if clean_path == '/api/extra/device-recovery/config':
            if not self.secure_endpoint():
                return
            try:
                data = json.loads(body or b'{}')
                if not isinstance(data, dict) or not isinstance(data.get('enabled'), bool):
                    raise ValueError("Device recovery configuration requires a boolean 'enabled' value.")
                payload = _device_loss_recovery_set_enabled(data['enabled'])
                status_code = 200 if (not data['enabled'] or payload.get('supported')) else 409
            except Exception as exc:
                status_code = 400
                payload = {'error': str(exc), 'code': 'invalid_request'}
            response_body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(status_code)
            self.send_header('content-length', str(len(response_body)))
            self.end_headers(content_type='application/json')
            self._write_http_bytes(response_body)
            return
        if clean_path.startswith('/api/extra/mcp/'):
            if not self.secure_endpoint():
                return
            try:
                data = json.loads(body or b'{}')
                if not isinstance(data, dict):
                    raise ValueError('MCP capability request body must be a JSON object')
                if clean_path == '/api/extra/mcp/reload':
                    if not args.mcpfile:
                        raise ValueError('No MCP configuration file is configured for this KoboldCpp backend.')
                    with mcp_reload_state_lock:
                        current_status = mcp_reload_state.get('status')
                        if current_status == 'running':
                            payload = dict(mcp_reload_state)
                            payload['accepted'] = False
                            status_code = 409
                        elif not mcp_reload_lock.acquire(False):
                            payload = dict(mcp_reload_state)
                            payload['accepted'] = False
                            payload['message'] = 'A backend MCP load or reload is already in progress. Retry when the current discovery finishes.'
                            status_code = 409
                        else:
                            started_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
                            mcp_reload_state.update({
                                'status': 'running',
                                'message': 'Reloading configured MCP servers and rediscovering their tools.',
                                'started_at': started_at,
                                'completed_at': None,
                                'provider_count': 0,
                                'tool_count': 0,
                                'providers': [],
                            })
                            threading.Thread(
                                target=_run_backend_mcp_reload,
                                args=(args,),
                                daemon=True,
                                name='KoboldCpp-MCP-Reload',
                            ).start()
                            payload = dict(mcp_reload_state)
                            payload['accepted'] = True
                            status_code = 202
                elif clean_path == '/api/extra/mcp/discover':
                    payload = mcp_capability_registry.discover(
                        intent=str(data.get('intent', data.get('query', ''))),
                        limit=data.get('limit', 10),
                        provider=str(data.get('provider', '')),
                        include_unclassified=data.get('include_unclassified', True) is not False,
                    )
                    status_code = 200
                elif clean_path == '/api/extra/mcp/invoke':
                    capability = str(data.get('capability', '')).strip()
                    arguments = data.get('arguments', {})
                    if not capability or not isinstance(arguments, dict):
                        raise ValueError('capability and object-valued arguments are required')
                    payload = mcp_capability_registry.invoke_capability(
                        capability, arguments, route_id=data.get('route_id')
                    )
                    status_code = 200
                else:
                    status_code = 404
                    payload = {'error': 'Unknown MCP capability endpoint', 'code': 'not_found'}
            except Exception as exc:
                status_code = 400
                payload = {'error': str(exc), 'code': getattr(exc, 'code', 'invalid_request'), 'details': getattr(exc, 'details', {})}
            response_body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(status_code)
            self.send_header('content-length', str(len(response_body)))
            self.end_headers(content_type='application/json')
            self._write_http_bytes(response_body)
            return
        if clean_path.startswith('/api/extra/context-management/'):
            if not self.secure_endpoint():
                return
            try:
                compact_route = clean_path == '/api/extra/context-management/compact'
                if compact_route:
                    if int(args.parallelrequests) > 1:
                        raise RuntimeError(
                            'Automatic context compaction is not available with continuous batching in this initial implementation'
                        )
                    native_compactor = make_native_compaction_generator(generate, maxctx)
                    # The artifact namespace includes the loaded model identity;
                    # a model switch must not reuse summaries produced by another model.
                    model_identity_parts = [str(friendlymodelname or ""), str(textName or "")]
                    try:
                        model_stat = os.stat(textName)
                        model_identity_parts.extend([str(model_stat.st_size), str(model_stat.st_mtime_ns)])
                    except (OSError, TypeError, ValueError):
                        pass
                    native_compactor.model_fingerprint = "|".join(model_identity_parts)
                    token_counter = lambda value: token_count_text(value, True)
                else:
                    native_compactor = None
                    token_counter = None
                payload = context_management.post(
                    clean_path,
                    self.headers,
                    body,
                    parallelrequests=args.parallelrequests,
                    token_count=token_counter,
                    generate=native_compactor,
                )
                status_code = 200
            except Exception as exc:
                if compact_route and int(args.parallelrequests) > 1:
                    status_code = 501
                    payload = {'error': str(exc), 'code': 'parallel_compaction_unsupported'}
                else:
                    status_code, payload = context_management.error_payload(exc)
            response_body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(status_code)
            self.send_header('content-length', str(len(response_body)))
            self.end_headers(content_type='application/json')
            self._write_http_bytes(response_body)
            return
        response_body = None
        response_code = 200
        if clean_path.startswith('/sdcpp/v1/') and not self.secure_endpoint():
            return

        cancel_match = re.fullmatch(r'/sdcpp/v1/jobs/([^/]+)/cancel', clean_path)
        if cancel_match:
            cancelled = sdcpp_cancel_job(cancel_match.group(1))
            if cancelled is None:
                response_code = 404
                response_body = json.dumps({'error': 'Job not found', 'code': 'job_not_found'}).encode()
            else:
                response_body = json.dumps(cancelled).encode()

        elif clean_path == '/sdcpp/v1/models/refresh':
            response_body = json.dumps({'errors': []}).encode()

        elif clean_path in ('/sdcpp/v1/models/load', '/sdcpp/v1/models/unload'):
            status = sdcpp_model_status()
            if clean_path.endswith('/load') and status['state'] == 'ready':
                status['already_loaded'] = True
            response_body = json.dumps(status).encode()

        elif clean_path.endswith('/api/extra/tokencount') or clean_path.endswith('/api/extra/tokenize'):
            if not self.secure_endpoint():
                return
            try:
                genparams = json.loads(body)
                countprompt = genparams.get('prompt', "")
                tcaddspecial = genparams.get('special', True)
                msgs = genparams.get('messages',[])
                if msgs and len(msgs) > 0 and not countprompt:
                    transform_genparams(genparams,4,args.jinja)
                    countprompt = genparams.get('prompt', "")
                countdata = tokenize_ids(countprompt,tcaddspecial)
                response_body = (json.dumps({"value": len(countdata),"ids": countdata, "prompt":countprompt}).encode())

            except Exception as e:
                utfprint("Count Tokens - Body Error: " + str(e))
                response_code = 400
                response_body = (json.dumps({"value": -1}).encode())

        elif clean_path.endswith('/api/extra/detokenize'):
            if not self.secure_endpoint():
                return
            try:
                genparams = json.loads(body)
                tokids = genparams.get('ids', [])
                addspecial = genparams.get('special', True)
                detokstr = detokenize_ids(tokids,addspecial)
                response_body = (json.dumps({"result": detokstr,"success":True}).encode())
            except Exception as e:
                utfprint("Detokenize Error: " + str(e))
                response_code = 400
                response_body = (json.dumps({"result": "","success":False}).encode())

        elif clean_path.endswith('/api/extra/json_to_grammar'):
            if not self.secure_endpoint():
                return
            try:
                genparams = json.loads(body)
                schema = genparams.get('schema', None)
                if not schema:
                    schema = genparams
                decoded = convert_json_to_gbnf(schema)
                response_body = (json.dumps({"result": decoded,"success":(True if decoded else False)}).encode())
            except Exception as e:
                utfprint("JSON to Grammar Error: " + str(e))
                response_code = 400
                response_body = (json.dumps({"result": "","success":False}).encode())

        elif clean_path.endswith('/api/extra/abort'):
            if not self.secure_endpoint():
                return
            multiuserkey = ""
            try:
                tempbody = json.loads(body)
                if isinstance(tempbody, dict):
                    multiuserkey = tempbody.get('genkey', "")
            except Exception:
                multiuserkey = ""
                pass
            if (multiuserkey=="" and requestsinqueue==0) or (multiuserkey!="" and multiuserkey==currentusergenkey):
                ag = handle.abort_generate()
                time.sleep(0.1) #short delay before replying
                response_body = (json.dumps({"success": ("true" if ag else "false"), "done":"true"}).encode())
                print("\nGeneration Aborted")
            elif (multiuserkey!="" and requestsinqueue>0):
                pendingabortkey = multiuserkey
                response_body = (json.dumps({"success": "true", "done":"false"}).encode())
            else:
                response_body = (json.dumps({"success": "false", "done":"false"}).encode())

        elif clean_path.endswith('/sdapi/v1/interrupt'):
            if not self.secure_endpoint():
                return
            image_genkey = ""
            try:
                tempbody = json.loads(body)
                if isinstance(tempbody, dict):
                    image_genkey = str(tempbody.get('genkey', ''))
            except Exception:
                pass
            # This endpoint is handled before acquiring modelbusy, allowing an
            # explicit UI cancellation to stop an in-flight image generation.
            # Requiring the active genkey prevents one client from cancelling a
            # different client's generation.
            with image_recovery_lock:
                image_abort_requested = bool(image_genkey and image_genkey == currgenimgkey)
                if image_abort_requested:
                    handle.sd_abort_generation()
            response_body = json.dumps({"success": image_abort_requested}).encode()

        elif clean_path.endswith('/api/extra/generate/check'):
            if not self.secure_endpoint():
                return
            pendtxtStr = ""
            multiuserkey = ""
            try:
                tempbody = json.loads(body)
                if isinstance(tempbody, dict):
                    multiuserkey = tempbody.get('genkey', "")
            except Exception:
                multiuserkey = ""

            if totalgens>0:
                if (multiuserkey=="" and multiuserkey==currentusergenkey and requestsinqueue==0) or (multiuserkey!="" and multiuserkey==currentusergenkey): #avoid leaking prompts when multiple users
                    pendtxt = handle.get_pending_output()
                    pendtxtStr = ctypes.string_at(pendtxt).decode("UTF-8","ignore")
            response_body = (json.dumps({"results": [{"text": pendtxtStr}]}).encode())

        elif clean_path.endswith('/api/extra/generate/recover'):
            # This endpoint is handled before modelbusy acquisition. It must
            # remain available while the original generation is still running.
            if not self.secure_endpoint():
                return
            try:
                recovery_request = json.loads(body or b"{}")
                recovery_genkey = recovery_request.get("genkey", "") if isinstance(recovery_request, dict) else ""
            except Exception:
                recovery_genkey = ""
            recovery_genkey = str(recovery_genkey or "").strip()
            if not recovery_genkey or len(recovery_genkey) > 256:
                response_code = 400
                response_body = json.dumps({"state": "invalid_request", "error": "A valid genkey is required."}).encode()
            else:
                recovery_record = generation_recovery_store.snapshot(recovery_genkey)
                if recovery_record is None:
                    response_code = 404
                    response_body = json.dumps({"state": "not_found", "genkey": recovery_genkey}).encode()
                else:
                    if recovery_record.get("state") == "running" and currentusergenkey == recovery_genkey and totalgens > 0:
                        try:
                            pending_output = handle.get_pending_output()
                            recovery_record["partial_text"] = ctypes.string_at(pending_output).decode("UTF-8", "ignore")
                        except Exception:
                            recovery_record["partial_text"] = ""
                    response_body = json.dumps(recovery_record, ensure_ascii=False, default=str).encode("utf-8")

        elif clean_path.endswith('/api/extra/last_logprobs'):
            if not self.secure_endpoint():
                return
            logprobsdict = None
            multiuserkey = ""
            try:
                tempbody = json.loads(body)
                if isinstance(tempbody, dict):
                    multiuserkey = tempbody.get('genkey', "")
            except Exception:
                multiuserkey = ""

            if totalgens>0:
                if (multiuserkey=="" and multiuserkey==currentusergenkey and requestsinqueue==0) or (multiuserkey!="" and multiuserkey==currentusergenkey): #avoid leaking prompts with multiple users
                    lastlogprobs = handle.last_logprobs()
                    logprobsdict = parse_last_logprobs(lastlogprobs)
            response_body = (json.dumps({"logprobs":logprobsdict}).encode())

        elif clean_path.endswith('/api/extra/multiplayer/status'):
            if not self.secure_endpoint():
                return
            if not has_multiplayer:
                response_body = (json.dumps({"error":"Multiplayer not enabled!"}).encode())
            else:
                sender = ""
                senderbusy = False
                try:
                    tempbody = json.loads(body)
                    if isinstance(tempbody, dict):
                        sender = tempbody.get('sender', "")
                        senderbusy = tempbody.get('senderbusy', False)
                except Exception:
                    pass
                if sender!="" and senderbusy:
                    multiplayer_lastactive[sender] = int(time.time())
                response_body = (json.dumps({"turn_major":multiplayer_turn_major,"turn_minor":multiplayer_turn_minor,"idle":self.get_multiplayer_idle_state(sender),"data_format":multiplayer_dataformat}).encode())

        elif clean_path.endswith('/api/extra/data/list'):
            if not self.secure_endpoint():
                return
            savedata = savedata_obj #writers replace the object, so keep one consistent snapshot for this request
            if savedata is None:
                response_body = (json.dumps([]).encode())
            else:
                output = []
                for i in range (net_save_slots):
                    if str(i) in savedata:
                        output.append(savedata[str(i)]["title"])
                    else:
                        output.append("")
                response_body = (json.dumps(output).encode())

        elif clean_path.endswith('/api/extra/data/load'):
            if not self.secure_endpoint():
                return
            loadid = -1
            try:
                tempbody = json.loads(body)
                loadid = tryparseint(tempbody.get('slot', 0),0)
            except Exception:
                loadid = -1
            savedata = savedata_obj #writers replace the object, so keep one consistent snapshot for this request
            if savedata is None or loadid < 0 or str(loadid) not in savedata:
                response_body = (json.dumps({"success":False,"data":None}).encode())
            else:
                response_body = (json.dumps({"success":True,"data":savedata[str(loadid)]}).encode())

        elif clean_path.endswith('/api/extra/data/save'):
            if not self.secure_endpoint():
                return
            if savedata_obj is None:
                response_code = 400
                response_body = (json.dumps({"success":False, "error":"SaveDataFile not enabled!"}).encode())
            else:
                try:
                    incoming_story = json.loads(body) # ensure submitted data is valid json
                    slotid = tryparseint(incoming_story.get('slot', -1),-1)
                    dataformat = incoming_story.get('format', "")
                    title = incoming_story.get('title', "")
                    if not title or title=="":
                        title = "Untitled Save"
                    storybody = incoming_story.get('data', None) #should be a compressed string
                    if slotid >= 0 and slotid < net_save_slots:  # we shall provide some fixed network save slots
                        saveneeded = False
                        saveaccepted = True
                        newstory = None
                        if storybody and storybody!="":
                            storybody = str(storybody)
                            if len(storybody) > (1024*1024*16): #limit each story to 16mb
                                saveaccepted = False
                                response_code = 400
                                response_body = (json.dumps({"success":False, "error":"Story is too long!"}).encode())
                            else:
                                newstory = {"title":title, "format":dataformat, "data":storybody}
                                saveneeded = True
                        else: #erasing existing story
                            if str(slotid) in savedata_obj:
                                saveneeded = True
                        if saveneeded:
                            if args.savedatafile and os.path.exists(os.path.abspath(args.savedatafile)):
                                try:
                                    with savedata_lock: #memory is only updated once the file was written
                                        newdata = dict(savedata_obj)
                                        if newstory:
                                            newdata[str(slotid)] = newstory
                                        else:
                                            newdata.pop(str(slotid), None)
                                        write_json_atomic(os.path.abspath(args.savedatafile), newdata)
                                        savedata_obj = newdata
                                    print(f"Data was saved to slot {slotid}")
                                    response_body = (json.dumps({"success":True, "error":""}).encode())
                                except OSError as e:
                                    utfprint("Remote Save Story - Write Error: " + str(e))
                                    response_code = 500
                                    response_body = (json.dumps({"success":False, "error":"Failed to write SaveDataFile!"}).encode())
                            else:
                                response_code = 400
                                response_body = (json.dumps({"success":False, "error":"SaveDataFile is missing!"}).encode())
                        elif saveaccepted:
                            response_body = (json.dumps({"success":True, "error":""}).encode())
                    else:
                        response_code = 400
                        response_body = (json.dumps({"success":False, "error":"No story submitted or invalid slot!"}).encode())
                except Exception as e:
                    utfprint("Remote Save Story - Body Error: " + str(e))
                    response_code = 400
                    response_body = (json.dumps({"success": False, "error":"Submitted story invalid!"}).encode())

        elif clean_path.endswith('/api/extra/multiplayer/getstory'):
            if not self.secure_endpoint():
                return
            if not has_multiplayer:
                response_body = ("".encode())
            elif multiplayer_story_data_compressed is None:
                response_body = ("".encode())
            else:
                response_body = multiplayer_story_data_compressed.encode()

        elif clean_path.endswith('/api/extra/multiplayer/setstory'):
            if not self.secure_endpoint():
                return
            if not has_multiplayer:
                response_code = 400
                response_body = (json.dumps({"success":False, "error":"Multiplayer not enabled!"}).encode())
            else:
                try:
                    incoming_story = json.loads(body) # ensure submitted data is valid json
                    fullupdate = incoming_story.get('full_update', False)
                    dataformat = incoming_story.get('data_format', "")
                    sender = incoming_story.get('sender', "")
                    storybody = incoming_story.get('data', None) #should be a compressed string
                    if storybody:
                        storybody = str(storybody)
                        if len(storybody) > (1024*1024*3): #limit story to 3mb
                            response_code = 400
                            response_body = (json.dumps({"success":False, "error":"Story is too long!"}).encode())
                        else:
                            multiplayer_story_data_compressed = str(storybody) #save latest story
                            multiplayer_dataformat = dataformat
                            if sender!="":
                                multiplayer_lastactive[sender] = int(time.time())
                            if fullupdate:
                                multiplayer_turn_minor = 1
                                multiplayer_turn_major += 1
                            else:
                                multiplayer_turn_minor += 1
                            response_body = (json.dumps({"success":True,"turn_major":multiplayer_turn_major,"turn_minor":multiplayer_turn_minor,"idle":self.get_multiplayer_idle_state(sender),"data_format":multiplayer_dataformat}).encode())
                    else:
                        response_code = 400
                        response_body = (json.dumps({"success":False, "error":"No story submitted!"}).encode())
                except Exception as e:
                    utfprint("Multiplayer Set Story - Body Error: " + str(e))
                    response_code = 400
                    response_body = (json.dumps({"success": False, "error":"Submitted story invalid!"}).encode())

        elif clean_path.startswith(("/api/extra/websearch")):
            if not self.secure_endpoint():
                return
            if args.websearch:
                try:
                    tempbody = json.loads(body)
                    searchstr = tempbody.get('q', "")
                    searchres = websearch(searchstr)
                    response_body = (json.dumps(searchres).encode())
                except Exception as e:
                    utfprint("WebSearch Parse Error: " + str(e))
                    response_code = 400
                    response_body = (json.dumps([]).encode())
            else:
                response_body = (json.dumps([]).encode())

        elif clean_path.startswith(("/api/admin/reload_config")):
            resp = {"success": False}
            if global_memory and args.admin and args.admindir and os.path.exists(args.admindir) and header_password_matches(self.headers, args.adminpassword):
                targetfile = ""
                baseconfig = ""
                try:
                    tempbody = json.loads(body)
                    if isinstance(tempbody, dict):
                        targetfile = tempbody.get('filename', "")
                        baseconfig = tempbody.get('baseconfig', tempbody.get('overrideconfig', ""))
                except Exception:
                    targetfile = ""
                if targetfile and targetfile!="":
                    if targetfile=="unload_model" or targetfile=="initial_model": #special request to simply unload model or swap back top intial model
                        print("Admin: Received request to unload model")
                        global_memory["restart_target"] = targetfile
                        global_memory["restart_override_base_config"] = ""
                        resp = {"success": True}
                    else:
                        dirpath = os.path.abspath(args.admindir)
                        allowed_files = get_current_admindir_list()
                        # Normalize requested target path
                        targetfilepath = os.path.abspath(os.path.join(dirpath, targetfile))

                        if (targetfile in allowed_files and os.path.commonpath([dirpath, targetfilepath]) == dirpath and os.path.exists(targetfilepath)):
                            global_memory["restart_override_base_config"] = "" # Jail enforcement
                            if targetfile and baseconfig:
                                baseconfigfilepath = os.path.abspath(os.path.join(dirpath, baseconfig))
                                if (baseconfig in allowed_files and os.path.commonpath([dirpath, baseconfigfilepath]) == dirpath and os.path.exists(baseconfigfilepath)):
                                    print(f"Admin: Override base config set to {baseconfig}")
                                    global_memory["restart_override_base_config"] = baseconfig
                            print(f"Admin: Received request to reload config to {targetfile}")
                            global_memory["restart_target"] = targetfile
                            resp = {"success": True}
            response_body = (json.dumps(resp).encode())

        elif clean_path.endswith('/set_tts_settings'): #return dummy response
            response_body = (json.dumps({"message": "Settings successfully applied"}).encode())

        elif clean_path=="/api/show": #ollama compatible
            response_body = (json.dumps({"parameters":"temperature 1.0","license":"Ollama Emulation. Running on KoboldCpp","modelfile":"KoboldCpp","capabilities":["completion"],"modified_at":"2025-01-01T01:00:00.0000000+00:00","details":{},"model_info":{}}).encode())

        elif clean_path=="/mcp": #simple mcp proxy
            if not self.secure_endpoint():
                return
            try:
                tempbody = json.loads(body)
                request_id = tempbody.get("id", None)
                method = tempbody.get("method","")
                if request_id is None: # notifications do not get a JSON-RPC response
                    response_code = 202
                    response_body = b''
                elif method == "initialize":
                    requested_version = tempbody.get("params", {}).get("protocolVersion", "2024-11-05")
                    reply = {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "protocolVersion": requested_version if requested_version else "2024-11-05",
                            "capabilities": {"tools": {"listChanged": False}},
                            "serverInfo": {"name": "mcp-koboldcpp", "version": "1.0.0"},
                        },
                    }
                    response_body = (json.dumps(reply).encode())
                elif method == "tools/list":
                    tools = mcp_capability_registry.exported_tools()
                    if args.websearch:
                        native_tool = get_koboldcpp_websearch_mcp_tool()
                        if not any(item.get("name") == native_tool.get("name") for item in tools if isinstance(item, dict)):
                            tools.append(native_tool)
                    reply = {"jsonrpc": "2.0", "id": request_id, "result": {"tools": tools}}
                    response_body = json.dumps(reply, ensure_ascii=False).encode()
                elif method == "tools/call":
                    foundtool = False
                    callparams = tempbody.get("params", {})
                    if not isinstance(callparams, dict):
                        raise ValueError("MCP tools/call params must be an object")
                    callname = callparams.get("name", "")
                    if args.websearch and callname == KOBOLDCPP_WEBSEARCH_MCP_TOOL_NAME:
                        foundtool = True
                        mcpresp = call_koboldcpp_websearch_mcp(request_id, callparams)
                        response_body = json.dumps(mcpresp).encode()
                    elif mcp_capability_registry.is_discovery_tool(callname):
                        foundtool = True
                        discovery = mcp_capability_registry.discovery_tool_call(callparams.get("arguments", {}))
                        mcpresp = {"jsonrpc": "2.0", "id": request_id, "result": {"content": [{"type": "text", "text": json.dumps(discovery, ensure_ascii=False)}], "isError": False}}
                        response_body = json.dumps(mcpresp, ensure_ascii=False).encode()
                    else:
                        try:
                            mcpresp = mcp_capability_registry.call_exported(callname, callparams.get("arguments", {}))
                            foundtool = True
                            if isinstance(mcpresp, dict):
                                mcpresp = dict(mcpresp)
                                mcpresp["id"] = request_id
                            response_body = json.dumps(mcpresp, ensure_ascii=False).encode()
                        except MCPCapabilityError:
                            foundtool = False
                    if not foundtool:
                        response_body = json.dumps({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32602, "message": "Tool not found"}}).encode()
                else:
                    response_body = (json.dumps({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not found"}}).encode())
            except Exception as e:
                print(f"MCP Call Error: {e}")
                response_code = 400
                response_body = (json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}).encode())

        elif clean_path=="/api/extra/shutdown":
            # if args.singleinstance:
            client_ip = self.client_address[0]
            is_local = client_ip in ('127.0.0.1', '::1', 'localhost')
            if is_local and args.singleinstance:
                response_body = (json.dumps({"success": True}).encode())
                self.send_response(response_code)
                self.send_header('content-length', str(len(response_body)))
                self.end_headers(content_type='application/json')
                self._write_http_bytes(response_body)
                print("\nReceived Shutdown Command! Shutting down...\n")
                time.sleep(1)
                global exitcounter
                exitcounter = 999
                sys.exit(0)
                return
            else:
                response_body = (json.dumps({"success": False}).encode())

        if response_body is not None:
            self.send_response(response_code)
            self.send_header('content-length', str(len(response_body)))
            self.end_headers(content_type='application/json')
            self._write_http_bytes(response_body)
            return

        reqblocking = False
        #handle rate limiting
        ratelimiter = int(args.ratelimit)
        if ratelimiter > 0:
            client_ip = self.client_address[0]
            lastdone = ratelimitlookup.get(client_ip, datetime.min)
            diff = (datetime.now() - lastdone).total_seconds()
            if diff < ratelimiter:
                self.send_response(503)
                self.end_headers(content_type='application/json')
                self._write_http_bytes(json.dumps({"detail": {
                        "msg": f"You are sending requests too quickly. Please try again in {int(ratelimiter-diff)} seconds.",
                        "type": "service_unavailable",
                    }}).encode())
                return
            ratelimitlookup[client_ip] = datetime.now()

        # Register eligible streaming requests before they can wait behind
        # modelbusy. Without this early queued record, a client that disconnects
        # while another operation (including ACM compaction) owns the model lock
        # can poll generate/recover before handle_request() creates its record.
        recovery_stream_api_format = None
        if clean_path.endswith('/api/extra/generate/stream'):
            recovery_stream_api_format = 2
        elif clean_path.endswith(('/v1/completions', '/v1/completion')) or clean_path == '/completions':
            recovery_stream_api_format = 3
        elif clean_path.endswith('/v1/chat/completions') or clean_path == '/chat/completions':
            recovery_stream_api_format = 4
        elif clean_path.endswith('/v1/responses') or clean_path == '/responses':
            recovery_stream_api_format = 8

        if recovery_stream_api_format is not None:
            if not self.secure_endpoint():
                return
            early_generation_auth = True
            try:
                recovery_request_params = json.loads(body or b"{}")
                if not isinstance(recovery_request_params, dict):
                    recovery_request_params = {}
            except Exception:
                recovery_request_params = {}
            recovery_is_streaming = (
                recovery_stream_api_format == 2
                or bool(recovery_request_params.get('stream', False))
            )
            try:
                recovery_defaults = gendefaults_parse_meta_field(args.gendefaults or '')
            except Exception:
                recovery_defaults = {}
            recovery_extra = recovery_request_params.get('kcpp_extra_args', {})
            if not isinstance(recovery_extra, dict):
                recovery_extra = {}
            keep_text_gen = recovery_extra.get(
                'keep_text_gen_on_disconnect',
                recovery_defaults.get('keep_text_gen_on_disconnect'),
            )
            recovery_genkey = str(recovery_request_params.get('genkey', '') or '').strip()
            recovery_eligible = bool(
                recovery_is_streaming
                and recovery_genkey
                and keep_text_gen is not None
                and tryparseint(keep_text_gen, 0)
                and tryparseint(args.parallelrequests, 1) <= 1
            )
            if recovery_eligible:
                if not generation_recovery_store.queue(recovery_genkey, recovery_stream_api_format):
                    self.send_response(409)
                    self.end_headers(content_type='application/json')
                    self._write_http_bytes(json.dumps({
                        'error': 'The supplied genkey is already associated with another recovery request.',
                        'code': 'recovery_genkey_conflict',
                    }).encode())
                    return
                pre_registered_recovery_genkey = recovery_genkey

        muint = int(args.queuelimit)
        if muint < 2 and ((args.transcribemodel and args.transcribemodel!="") or (args.sdmodel and args.sdmodel!="") or (args.ttsmodel and args.ttsmodel!="") or (args.embeddingsmodel and args.embeddingsmodel!="")):
            muint = 2 # this prevents errors when using voice/img together with text
        if args.parallelrequests > 1 and muint <=0:
            muint = queue_concurrent_limit # required for batching
        multiuserlimit = (muint if muint > 0 else queue_concurrent_limit)
        if muint > 0 and requestsinqueue < multiuserlimit:
            reqblocking = True
            requestsinqueue += 1
        if not modelbusy.acquire(blocking=reqblocking):
            if reqblocking:
                requestsinqueue = (requestsinqueue - 1) if requestsinqueue > 0 else 0
            if pre_registered_recovery_genkey:
                generation_recovery_store.remove(pre_registered_recovery_genkey)
            self.send_response(503)
            self.end_headers(content_type='application/json')
            self._write_http_bytes(json.dumps({"detail": {
                    "msg": "Server is busy; please try again later.",
                    "type": "service_unavailable",
                }}).encode())
            return
        is_batchable_req = False
        if reqblocking:
            requestsinqueue = (requestsinqueue - 1) if requestsinqueue > 0 else 0

        # Batching releases modelbusy, so track all in-flight requests separately.
        with batched_cond:
            global_memory["active_requests"] = global_memory.get("active_requests", 0) + 1

        # handle endpoints that require mutex locking and handle actual gens
        accepted_request = False
        try:
            sse_stream_flag = False
            api_format = 0 #1=basic,2=kai,3=oai,4=oai-chat,5=interrogate,6=ollama,7=ollamachat,8=oai-responses,9=anthropic-messages
            is_imggen = False
            is_comfyui_imggen = False
            is_oai_imggen = False
            is_oai_imgedit = False
            is_sdcpp_imggen = False
            is_img_upscale = False
            is_transcribe = False
            is_tts = False
            is_embeddings = False
            is_ollama_embeddings = False
            is_music_codes = False
            is_music_audio = False
            response_body = None
            use_jinja = args.jinja
            if clean_path.endswith('/api/admin/check_state'):
                if global_memory and args.admin and args.admindir and os.path.exists(args.admindir) and header_password_matches(self.headers, args.adminpassword):
                    accepted_request = True
                    cur_states = []
                    for sl in range(savestate_limit): #0,1,2,3
                        oldstate = handle.calc_old_state_kv(sl)
                        oldtokencnt = handle.calc_old_state_tokencount(sl)
                        cur_states.append({"tokens":oldtokencnt,"size":oldstate})
                    newstate = handle.calc_new_state_kv()
                    newtokencnt = handle.calc_new_state_tokencount()
                    response_body = (json.dumps({"success": True, "old_states":cur_states, "new_state_size":newstate, "new_tokens":newtokencnt}).encode())
                else:
                    response_body = (json.dumps({"success": False, "old_states":[], "new_state_size":0, "new_tokens":0}).encode())
            elif clean_path.endswith('/api/admin/load_state'):
                if global_memory and savestate_limit>0 and args.admin and args.admindir and os.path.exists(args.admindir) and header_password_matches(self.headers, args.adminpassword):
                    accepted_request = True
                    targetslot = 0
                    try:
                        tempbody = json.loads(body)
                        if isinstance(tempbody, dict):
                            targetslot = tempbody.get('slot', 0)
                    except Exception:
                        pass
                    targetslot = (targetslot if targetslot<savestate_limit else 0)
                    result = handle.load_state_kv(targetslot)
                    tokencnt = handle.calc_new_state_tokencount()
                    response_body = (json.dumps({"success": result, "new_tokens":tokencnt}).encode())
                else:
                    response_body = (json.dumps({"success": False, "new_tokens":0}).encode())
            elif clean_path.endswith('/api/admin/save_state'):
                if global_memory and savestate_limit>0 and args.admin and args.admindir and os.path.exists(args.admindir) and header_password_matches(self.headers, args.adminpassword):
                    accepted_request = True
                    targetslot = 0
                    try:
                        tempbody = json.loads(body)
                        if isinstance(tempbody, dict):
                            targetslot = tempbody.get('slot', 0)
                    except Exception:
                        pass
                    targetslot = (targetslot if targetslot<savestate_limit else 0)
                    result = handle.save_state_kv(targetslot)
                    tokencnt = handle.calc_new_state_tokencount()
                    response_body = (json.dumps({"success": (result>0), "new_state_size":result, "new_tokens":tokencnt}).encode())
                else:
                    response_body = (json.dumps({"success": False, "new_state_size":0, "new_tokens":0}).encode())
            elif clean_path.endswith('/api/admin/clear_state'):
                if global_memory and savestate_limit>0 and args.admin and args.admindir and os.path.exists(args.admindir) and header_password_matches(self.headers, args.adminpassword):
                    accepted_request = True
                    result = handle.clear_state_kv()
                    response_body = (json.dumps({"success": result}).encode())
                else:
                    response_body = (json.dumps({"success": False}).encode())
            elif clean_path.startswith('/api/upload/image') or clean_path.startswith("/upload/image"): #comfyui compatible
                if not self.secure_endpoint():
                    return
                accepted_request = True
                lastuploadedcomfyimg = b''
                formdata = self.extract_formdata_from_file_upload(body)
                if "file" in formdata and formdata["file"]:
                    lastuploadedcomfyimg = formdata["file"]
                response_body = (json.dumps({"name": "kcpp_img2img.jpg", "subfolder": "", "type": "input"}).encode())
            elif clean_path.endswith('/request'):
                api_format = 1
            elif clean_path.endswith(('/api/v1/generate', '/api/latest/generate')):
                api_format = 2
            elif clean_path.endswith('/api/extra/generate/stream'):
                api_format = 2
                sse_stream_flag = True
            elif clean_path.endswith('/v1/completions') or clean_path.endswith('/v1/completion') or clean_path=='/completions':
                api_format = 3
            elif clean_path.endswith('/v1/chat/completions') or clean_path=='/chat/completions':
                api_format = 4
            elif clean_path.endswith('/sdapi/v1/interrogate'):
                api_format = 5
            elif clean_path.endswith('/api/generate'): #ollama
                api_format = 6
            elif clean_path.endswith('/api/chat'): #ollama
                api_format = 7
            elif clean_path.endswith('/v1/responses') or clean_path=='/responses': #oai-responses
                api_format = 8
            elif clean_path.endswith('/v1/messages') or clean_path=='/messages': #anthropic
                api_format = 9
            elif clean_path.endswith('/sdapi/v1/extra-single-image') or clean_path.endswith('/sdapi/v1/upscale'):
                is_img_upscale = True
            elif clean_path=="/prompt" or clean_path=="/images/generations" or clean_path.endswith('/v1/images/generations') or clean_path=="/images/edits" or clean_path.endswith('/v1/images/edits') or clean_path.endswith('/sdapi/v1/txt2img') or clean_path.endswith('/sdapi/v1/img2img') or clean_path=='/sdcpp/v1/img_gen':
                is_imggen = True
                if clean_path=="/prompt":
                    is_comfyui_imggen = True
                elif clean_path=='/sdcpp/v1/img_gen':
                    is_sdcpp_imggen = True
                elif clean_path.endswith('/v1/images/generations') or clean_path=="/images/generations":
                    is_oai_imggen = True
                elif clean_path.endswith('/v1/images/edits') or clean_path=="/images/edits":
                    is_oai_imggen = True
                    is_oai_imgedit = True
            elif clean_path.endswith('/api/extra/transcribe') or clean_path.endswith('/api/extra/music/transcribe') or clean_path.endswith('/v1/audio/transcriptions') or clean_path=="/audio/transcriptions":
                is_transcribe = True
            elif clean_path.endswith('/api/extra/tts') or clean_path.endswith('/v1/audio/speech') or clean_path=="/audio/speech" or clean_path.endswith('/tts_to_audio'):
                is_tts = True
            elif clean_path.endswith('/api/extra/embeddings') or clean_path.endswith('/v1/embeddings') or clean_path=="/api/embed":
                is_embeddings = True
                is_ollama_embeddings = (clean_path=="/api/embed")
            elif clean_path.endswith('/api/extra/music/prepare'):
                is_music_codes = True
            elif clean_path.endswith('/api/extra/music/generate'):
                is_music_audio = True

            if response_body is not None:
                self.send_response(response_code)
                self.send_header('content-length', str(len(response_body)))
                self.end_headers(content_type='application/json')
                self._write_http_bytes(response_body)
            elif is_imggen or is_img_upscale or is_transcribe or is_tts or is_embeddings or is_music_codes or is_music_audio or api_format > 0:
                if not is_sdcpp_imggen and not early_generation_auth and not self.secure_endpoint():
                    return
                accepted_request = True
                global last_req_time
                last_req_time = time.time()

                if api_format == 5 and not has_vision_support and not (autoswapmode and mmprojName is not None):
                    self.send_response(503)
                    self.end_headers(content_type='application/json')
                    self._write_http_bytes(json.dumps({"detail": {
                            "msg": "No Vision model loaded",
                            "type": "service_unavailable",
                        }}).encode())
                    return

                genparams = None
                try:
                    genparams = json.loads(body)
                except Exception:
                    genparams = None
                    if is_transcribe: #fallback handling of file uploads
                        formdata = self.extract_multipart_formdata(body)
                        uploaded_files = formdata.get("files", {})
                        if uploaded_files.get("file"):
                            genparams = dict(formdata.get("fields", {}))
                            genparams["audio_data"] = uploaded_files["file"][0]
                    elif is_oai_imgedit:
                        genparams = self.extract_oai_image_edit_formdata(body)

                    if not genparams:
                        utfprint("Body Err: " + str(body))
                        self.send_response(500)
                        self.end_headers(content_type='application/json')
                        self._write_http_bytes(json.dumps({"detail": {
                        "msg": "Error parsing input.",
                        "type": "bad_input",
                        }}).encode())
                        return

                # Embedded Horde chat jobs mandate jinja
                if is_sdcpp_imggen:
                    genparams = sdcpp_native_to_genparams(genparams)
                if genparams.get("is_chat_job") is True:
                    use_jinja = True

                gendefaults = gendefaults_parse_meta_field(args.gendefaults or '')
                gen_new_keys = {k: v for k, v in gendefaults.items() if k not in genparams}
                #special handling for some params that should be overwritten if equal to literal string default
                special_fields = ["sampler_name", "scheduler"]
                for field in special_fields:
                    if field in genparams and isinstance(genparams[field], str):
                        genparams[field] = genparams[field].lower()
                special_fields_overwrite = {}
                if not args.gendefaultsoverwrite:
                    for field in special_fields:
                        if genparams.get(field, "default") == "default" and field in gendefaults:
                            value = gendefaults.get(field, "default")
                            if isinstance(value, str):
                                value = value.lower()
                            special_fields_overwrite[field] = value
                genparams.update(gendefaults if args.gendefaultsoverwrite else gen_new_keys)
                genparams.update(special_fields_overwrite)

                trunc_len = 10000
                if args.debugmode >= 1:
                    trunc_len = 40000

                # payload modifications for lcpp endpoint. we detect this by the timings_per_token field existing
                if "timings_per_token" in genparams:
                    genparams["continue_assistant_turn"] = True
                    genparams["encapsulate_thinking"] = True

                printablegenparams_raw = truncate_long_json(genparams,trunc_len)
                utfprint("\nInput: " + json.dumps(printablegenparams_raw,ensure_ascii=False),1)

                # transform genparams (only used for text gen) first
                genparams = transform_genparams(genparams, api_format, use_jinja)

                if api_format > 0:
                    effective_context = tryparseint(
                        genparams.get('max_context_length', maxctx), maxctx
                    )
                    if maxctx > 0:
                        effective_context = min(effective_context, maxctx)
                    decision = context_management.preflight(
                        self.headers, genparams, effective_context, token_count_text,
                        parallelrequests=args.parallelrequests,
                    )
                    if not decision.get('allowed', True):
                        reason = decision.get('reason', 'context_maintenance_required')
                        if reason == 'context_usage_unavailable':
                            status_code = 503
                            error_code = 'context_usage_unavailable'
                        elif reason == 'parallel_compaction_unsupported':
                            status_code = 501
                            error_code = 'parallel_compaction_unsupported'
                        else:
                            status_code = 409
                            error_code = 'context_maintenance_required'
                        error_body = json.dumps({
                            'error': reason,
                            'code': error_code,
                            'context_status': decision.get('status'),
                        }, ensure_ascii=False).encode('utf-8')
                        self.send_response(status_code)
                        self.send_header('content-length', str(len(error_body)))
                        self.end_headers(content_type='application/json')
                        self._write_http_bytes(error_body)
                        return
                    max_allowed = decision.get('max_completion_tokens')
                    if isinstance(max_allowed, int) and max_allowed > 0:
                        requested_max = tryparseint(
                            genparams.get('max_length', args.defaultgenamt), args.defaultgenamt
                        )
                        genparams['max_length'] = min(requested_max, max_allowed)
                if args.debugmode >= 1:
                    printablegenparams = truncate_long_json(genparams,trunc_len)
                    utfprint("\nAdapted Input: " + json.dumps(printablegenparams),1)

                if args.foreground:
                    bring_terminal_to_foreground()

                #if it's a non-batchable request and we already have batching ongoing, stall this request
                if batched_request_runner_count > 0 and not continuous_batching_python_eligible(genparams, api_format):
                    with batched_cond:
                        while batched_request_runner_count > 0:
                            batched_cond.wait()

                if api_format > 0: #text gen
                    # Check if streaming chat completions, if so, set stream mode to true
                    if (api_format == 4 or api_format == 3 or api_format == 8 or api_format == 9) and "stream" in genparams and genparams["stream"]:
                        sse_stream_flag = True
                    if (api_format == 6 or api_format == 7) and genparams.get('stream', True):
                        sse_stream_flag = True
                    if continuous_batching_python_eligible(genparams, api_format):
                        genparams['_batch_expected'] = True
                        modelbusy.release()
                        is_batchable_req = True
                        with batched_cond:
                            batched_request_runner_count += 1

                    keep_text_gen = genparams.get('kcpp_extra_args', {}).get('keep_text_gen_on_disconnect', gendefaults.get('keep_text_gen_on_disconnect'))
                    # batched generations cannot be recovered through generate/check, so those still abort
                    genparams['_keep_on_disconnect'] = bool(keep_text_gen is not None and tryparseint(keep_text_gen, 0) and tryparseint(args.parallelrequests, 1) <= 1)
                    gendat = asyncio.run(self.handle_request(genparams, api_format, sse_stream_flag))
                    if genparams.pop('_client_disconnected', False):
                        return

                    try:
                        modelNameToReturn = friendlymodelname
                        if autoswapmode and textName is not None:
                            modelNameToReturn = textName
                        if api_format in (3, 4) and gendat and gendat.get('error'):
                            genresp = json.dumps(gendat).encode()
                            if genparams.get('_sse_stream_started', False):
                                self._write_http_bytes(b'data: ' + genresp + b'\n\ndata: [DONE]\n\n')
                                self.wfile.flush()
                                self.close_connection = True
                            else:
                                # Once keepalives start, errors use the same JSON
                                # body and the already committed HTTP 200 status.
                                if not genparams.get('_json_keepalive_started', False):
                                    self.send_response(500)
                                    self.send_header('content-length', str(len(genresp)))
                                    self.end_headers(content_type='application/json')
                                self._write_http_bytes(genresp)
                            return
                        # Headers are already sent when streaming
                        if not sse_stream_flag:
                            genresp = (json.dumps(gendat).encode())
                            if not genparams.get('_json_keepalive_started', False):
                                self.send_response(200)
                                self.send_header('content-length', str(len(genresp)))
                                self.end_headers(content_type='application/json')
                            self._write_http_bytes(genresp)
                        elif api_format == 8 and genparams.get('using_openai_tools', False):
                            if genparams.get('_sse_stream_finished', False):
                                return
                            self.send_oai_responses_fake_stream(gendat)
                            genparams['_sse_stream_finished'] = True
                        elif (api_format == 4 or api_format == 7 or api_format == 9) and genparams.get('using_openai_tools', False): #special case, fake streaming for tool calls
                            if genparams.get('_sse_stream_finished', False):
                                return
                            # we only send content_text and reasoning_text if tools aren't used. they contain the balance of the output after sync_toolcall_potential_triggered was triggered
                            content_text = genparams.get('sync_toolcall_extra_content', "") #populated by the sse call, we don't use gendat['choices'][0]['message'].get('content', None)
                            reasoning_text = genparams.get('sync_toolcall_extra_reasoning_content', "")
                            toolsdata_res = []
                            try:
                                if api_format == 4:
                                    toolsdata_res = gendat['choices'][0]['message']['tool_calls']
                                    if toolsdata_res and len(toolsdata_res)>0:
                                        toolsdata_res[0]["index"] = 0 # need to add an index for OWUI
                                elif api_format == 7:
                                    toolsdata_res = gendat.get("message", {}).get("tool_calls", [])
                                elif api_format == 9:
                                    # gendat["content"] is a list of Anthropic content blocks; pull out the tool_use ones and reformat to OAI shape for the shared emission code
                                    for block in gendat.get("content", []):
                                        if block.get("type") == "tool_use":
                                            toolsdata_res.append({
                                                "id": block.get("id", f"toolu_{random.randint(1000000,9999999)}"),
                                                "type": "function",
                                                "function": {
                                                    "name": block.get("name", ""),
                                                    "arguments": block.get("input", {})  # already a dict
                                                }
                                            })
                            except Exception:
                                toolsdata_res = []

                            if api_format == 7: # Ollama fake-stream for tool calls
                                created_at = str(datetime.now(timezone.utc).isoformat())
                                if not content_text and genparams.get('sync_toolcall_stream_ineligible', False):
                                    content_text = gendat.get("message", {}).get("content", "")
                                if content_text or toolsdata_res:
                                    chunk_msg = {"role":"assistant","content":"" if toolsdata_res else (content_text or "")}
                                    if toolsdata_res:
                                        chunk_msg["tool_calls"] = toolsdata_res
                                    chunk = {"model":modelNameToReturn,"created_at":created_at,"message":chunk_msg,"done":False}
                                    self._write_http_bytes(f'{json.dumps(chunk)}\n'.encode())
                                    self.wfile.flush()
                                final_msg = {"role":"assistant","content":""}
                                final_chunk = {"model":modelNameToReturn,"created_at":created_at,"message":final_msg,"done":True,"done_reason":gendat.get("done_reason", currfinishreason),"total_duration":gendat.get("total_duration", 1),"load_duration":gendat.get("load_duration", 1),"prompt_eval_count":gendat.get("prompt_eval_count", handle.get_last_input_count()),"prompt_eval_duration":gendat.get("prompt_eval_duration", 1),"eval_count":gendat.get("eval_count", handle.get_last_token_count()),"eval_duration":gendat.get("eval_duration", 1)}
                                self._write_http_bytes(f'{json.dumps(final_chunk)}\n'.encode())
                                self.wfile.flush()

                            elif api_format == 9: # Anthropic fake-stream for tool calls
                                req_id_suffix = genparams.get('oai_uniqueid', 1)
                                message_started, block_index, block_open = genparams.get('_anthropic_stream_state', (False, 0, False))
                                if not message_started:
                                    start_msg = {"type": "message", "id": f"msg_A{req_id_suffix}", "role": "assistant", "model": modelNameToReturn, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": gendat['usage']['input_tokens'], "output_tokens": 0}}
                                    self._write_http_bytes(f'event: message_start\ndata: {json.dumps({"type":"message_start","message":start_msg})}\n\n'.encode())
                                if block_open:
                                    self._write_http_bytes(f'event: content_block_stop\ndata: {json.dumps({"type":"content_block_stop","index":block_index})}\n\n'.encode())
                                    block_index += 1

                                # optional leading text (content that arrived before the tool tag)
                                content_text = genparams.get('sync_toolcall_extra_content', "")
                                if genparams.get('sync_toolcall_stream_ineligible', False):
                                    content_text = ''.join(block.get('text', '') for block in gendat['content'] if block['type'] == 'text')

                                # tool_use blocks
                                if toolsdata_res and len(toolsdata_res) > 0:
                                    for tool_call in toolsdata_res:
                                        func = tool_call.get("function", {})
                                        raw_args = func.get("arguments", {})
                                        if isinstance(raw_args, str):
                                            try:
                                                raw_args = json.loads(raw_args)
                                            except Exception:
                                                raw_args = {}
                                        tc_id = tool_call.get("id", f"toolu_{random.randint(1000000,9999999)}")
                                        tc_name = func.get("name", "")
                                        # Start block with EMPTY input — the actual args come in the delta
                                        tc_block = {"type": "tool_use", "id": tc_id, "name": tc_name, "input": {}}
                                        self._write_http_bytes(f'event: content_block_start\ndata: {json.dumps({"type":"content_block_start","index":block_index,"content_block":tc_block})}\n\n'.encode())
                                        # Deliver the args as a single input_json_delta
                                        self._write_http_bytes(f'event: content_block_delta\ndata: {json.dumps({"type":"content_block_delta","index":block_index,"delta":{"type":"input_json_delta","partial_json":json.dumps(raw_args)}})}\n\n'.encode())
                                        self._write_http_bytes(f'event: content_block_stop\ndata: {json.dumps({"type":"content_block_stop","index":block_index})}\n\n'.encode())
                                        block_index += 1
                                else:
                                    if content_text: # no tool call found, just send contents
                                        self._write_http_bytes(f'event: content_block_start\ndata: {json.dumps({"type":"content_block_start","index":block_index,"content_block":{"type":"text","text":""}})}\n\n'.encode())
                                        self._write_http_bytes(f'event: content_block_delta\ndata: {json.dumps({"type":"content_block_delta","index":block_index,"delta":{"type":"text_delta","text":content_text}})}\n\n'.encode())
                                        self._write_http_bytes(f'event: content_block_stop\ndata: {json.dumps({"type":"content_block_stop","index":block_index})}\n\n'.encode())
                                        block_index += 1

                                stop_reason = "tool_use" if toolsdata_res else ("end_turn" if currfinishreason == "stop" else "max_tokens")
                                self._write_http_bytes(f'event: message_delta\ndata: {json.dumps({"type":"message_delta","delta":{"stop_reason":stop_reason,"stop_sequence":None},"usage":gendat["usage"]})}\n\n'.encode())
                                self._write_http_bytes(f'event: message_stop\ndata: {json.dumps({"type":"message_stop"})}\n\n'.encode())
                                self.wfile.flush()

                            # OpenAI fake-stream path (format 4)
                            else:
                                chatcmpl_id = gendat['id']
                                if not genparams.get('sync_toolcall_first_role_sent', False): # Send role chunk first, if needed
                                    genparams['sync_toolcall_first_role_sent'] = True
                                    chunk_role = json.dumps({
                                        "id": chatcmpl_id,
                                        "object": "chat.completion.chunk",
                                        "created": int(time.time()),
                                        "model": modelNameToReturn,
                                        "choices": [{"index": 0, "finish_reason": None, "delta": {"role": "assistant"}}]
                                    })
                                    self._write_http_bytes(f"data: {chunk_role}\n\n".encode())
                                    self.wfile.flush()

                                # if no valid tool splitter, we have to do 100% synchronous
                                if not content_text and not reasoning_text and genparams.get('sync_toolcall_stream_ineligible', False):
                                    temp_content = ""
                                    temp_reasoning = ""
                                    try:
                                        temp_content = gendat['choices'][0]['message'].get('content', None)
                                    except Exception:
                                        temp_content = None
                                    try:
                                        temp_reasoning = gendat['choices'][0]['message'].get('reasoning_content', None)
                                    except Exception:
                                        temp_reasoning = None
                                    if temp_content and not temp_reasoning: #fix incorrect reasoning sent as content
                                        thinkstrips = [item["start"] for item in thinkformats] #start thinking tags
                                        thinksplitters = [item["end"] for item in thinkformats] #end thinking tags
                                        for tsp in thinksplitters:
                                            if tsp in temp_content:
                                                parts = temp_content.split(tsp, 1)
                                                temp_reasoning = parts[0]
                                                temp_content = parts[1]
                                                for ts in thinkstrips:
                                                    temp_reasoning = temp_reasoning.replace(ts, "")

                                    if temp_reasoning:
                                        chunk_content = json.dumps({
                                            "id": chatcmpl_id,
                                            "object": "chat.completion.chunk",
                                            "created": int(time.time()),
                                            "model": modelNameToReturn,
                                            "choices": [{"index": 0, "finish_reason": None, "delta": {"reasoning_content": temp_reasoning}}]
                                        })
                                        self._write_http_bytes(f"data: {chunk_content}\n\n".encode())
                                        self.wfile.flush()
                                    if temp_content:
                                        chunk_content = json.dumps({
                                            "id": chatcmpl_id,
                                            "object": "chat.completion.chunk",
                                            "created": int(time.time()),
                                            "model": modelNameToReturn,
                                            "choices": [{"index": 0, "finish_reason": None, "delta": {"content": temp_content}}]
                                        })
                                        self._write_http_bytes(f"data: {chunk_content}\n\n".encode())
                                        self.wfile.flush()

                                # Send tool calls incrementally in OpenAI format
                                if toolsdata_res and len(toolsdata_res) > 0:
                                    for idx, tool_call in enumerate(toolsdata_res):
                                        tc_meta = {
                                            "index": idx,
                                            "id": tool_call.get("id", f"call_{idx}"),
                                            "type": "function",
                                            "function": {
                                                "name": tool_call.get("function", {}).get("name", ""),
                                                "arguments": ""
                                            }
                                        }
                                        chunk_meta = json.dumps({
                                            "id": chatcmpl_id,
                                            "object": "chat.completion.chunk",
                                            "created": int(time.time()),
                                            "model": modelNameToReturn,
                                            "choices": [{"index": 0, "finish_reason": None, "delta": {"tool_calls": [tc_meta]}}]
                                        })
                                        self._write_http_bytes(f"data: {chunk_meta}\n\n".encode())
                                        self.wfile.flush()

                                        args_str = tool_call.get("function", {}).get("arguments", "{}")
                                        if isinstance(args_str, dict):
                                            args_str = json.dumps(args_str)
                                        tc_args = {
                                            "index": idx,
                                            "function": {"arguments": args_str}
                                        }
                                        chunk_args = json.dumps({
                                            "id": chatcmpl_id,
                                            "object": "chat.completion.chunk",
                                            "created": int(time.time()),
                                            "model": modelNameToReturn,
                                            "choices": [{"index": 0, "finish_reason": None, "delta": {"tool_calls": [tc_args]}}]
                                        })
                                        self._write_http_bytes(f"data: {chunk_args}\n\n".encode())
                                        self.wfile.flush()
                                else:
                                    # Send remaining buffered content if no tool calls were made
                                    if reasoning_text:
                                        chunk_content = json.dumps({
                                            "id": chatcmpl_id,
                                            "object": "chat.completion.chunk",
                                            "created": int(time.time()),
                                            "model": modelNameToReturn,
                                            "choices": [{"index": 0, "finish_reason": None, "delta": {"reasoning_content": reasoning_text}}]
                                        })
                                        self._write_http_bytes(f"data: {chunk_content}\n\n".encode())
                                        self.wfile.flush()
                                    if content_text:
                                        chunk_content = json.dumps({
                                            "id": chatcmpl_id,
                                            "object": "chat.completion.chunk",
                                            "created": int(time.time()),
                                            "model": modelNameToReturn,
                                            "choices": [{"index": 0, "finish_reason": None, "delta": {"content": content_text}}]
                                        })
                                        self._write_http_bytes(f"data: {chunk_content}\n\n".encode())
                                        self.wfile.flush()

                                # Final chunk
                                chunk_final = json.dumps({
                                    "id": chatcmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": modelNameToReturn,
                                    "choices": [{"index": 0, "finish_reason": gendat['choices'][0]['finish_reason'], "delta": {}}]
                                })
                                self._write_http_bytes(f"data: {chunk_final}\n\n".encode())
                                strop = genparams.get("stream_options", None)
                                if strop and strop.get("include_usage", False):
                                    chunk_usage = json.dumps({
                                        "id": chatcmpl_id,
                                        "object": "chat.completion.chunk",
                                        "created": int(time.time()),
                                        "model": modelNameToReturn,
                                        "choices": [],
                                        "usage": gendat["usage"]
                                    })
                                    self._write_http_bytes(f"data: {chunk_usage}\n\n".encode())
                                self._write_http_bytes("data: [DONE]\n\n".encode())
                                self.wfile.flush()
                            self.close_connection = True
                    except Exception as ex:
                        self.close_connection = True
                        utfprint(ex,1)
                        print("Generate: The response could not be sent, maybe connection was terminated?")
                        handle.abort_generate()
                        time.sleep(0.2) #short delay
                    return

                elif is_img_upscale: #esrgan upscale
                    try:
                        gen = sd_upscale(genparams)
                        genresp = (json.dumps({"html_info":"<p>Postprocess upscale by: 2.0, Postprocess upscaler: ESRGAN_4x</p>","image":gen}).encode())
                        self.send_response(200)
                        self.send_header('content-length', str(len(genresp)))
                        self.end_headers(content_type='application/json')
                        self._write_http_bytes(genresp)
                    except Exception as ex:
                        utfprint(ex,1)
                        print("Upscale Image: The response could not be sent, maybe connection was terminated?")
                        time.sleep(0.2) #short delay
                    return
                elif is_imggen: #image gen
                    keepalive_started = False
                    final_write_started = False
                    recovery_genkey = ''
                    sdcpp_created = 0
                    try:
                        send_keepalive = bool(tryparseint(genparams.get('keepalive', False), 0))
                        recovery_params = copy.deepcopy(genparams)
                        recovery_genkey = genparams.get('genkey', '')
                        recovery_model = imageName if autoswapmode and imageName is not None else friendlysdmodelname
                        with image_recovery_lock:
                            currgenimgkey = recovery_genkey
                        if is_comfyui_imggen:
                            lastgeneratedcomfyimg = b''
                            genparams = sd_comfyui_tranform_params(genparams)
                        elif is_oai_imgedit:
                            genparams = sd_oai_transform_edit_params(genparams)
                        elif is_oai_imggen:
                            genparams = sd_oai_transform_params(genparams)
                        if not genparams.get('lora'):
                            # process <lora:name:multiplier> syntax
                            prompt, loras = extract_loras_from_prompt(genparams['prompt'])
                            if loras:
                                genparams['prompt'] = prompt
                                genparams['lora'] = lora_map_name_to_path(loras)
                        abort_gen = handle.sd_abort_generation
                        override_abort_gen = genparams.get('kcpp_extra_args', {}).get('keep_image_gen_on_disconnect', gendefaults.get('keep_image_gen_on_disconnect'))
                        if override_abort_gen is not None and tryparseint(override_abort_gen, 1): #enable keepalive on poor connection mode
                            abort_gen = None
                            send_keepalive = True
                        # Cloudflare proxy heuristic, trigger keepalive if cloudflare is detected
                        if self.headers.get('CF-Connecting-IP') and not is_sdcpp_imggen:
                            send_keepalive = True
                        if is_sdcpp_imggen:
                            sdcpp_created = int(time.time() * 1000)
                            with image_recovery_lock:
                                sdcpp_last_job = None
                                sdcpp_current_job = {
                                    'id': 'job_koboldcpp', 'kind': 'img_gen', 'status': 'generating',
                                    'created': sdcpp_created, 'started': sdcpp_created, 'completed': None,
                                    'queue_position': 0, 'result': None, 'error': None,
                                }
                        if send_keepalive:
                            # Close-delimited JSON works with HTTP/1.0 and HTTP/1.1.
                            # No Content-Length: the body includes periodic whitespace.
                            self.close_connection = True
                            self.send_response(200)
                            self.send_header('connection', 'close')
                            self.send_header('X-Accel-Buffering', 'no')
                            self.end_headers(content_type='application/json')
                            keepalive_started = True
                        gen = asyncio.run(self.handle_image_request(sd_generate, genparams, abort_gen, send_keepalive))
                        gendat = gen["data"]
                        genanim = gen["animated"]
                        gendatextra = gen["data_extra"]
                        genfinalframe = gen["final_frame"]
                        geninfo = json.dumps(gen["info"]) # sdapi really expects a stringified JSON
                        genresp = None
                        if gendat:
                            recovery_prompt = recovery_params.get('prompt', '')
                            recovery_negative_prompt = recovery_params.get('negative_prompt', '')
                            if recovery_negative_prompt:
                                recovery_prompt = f"{recovery_prompt} ### {recovery_negative_prompt}"
                            completed_payload = json.dumps({
                                "images": [gendat],
                                "parameters": recovery_params,
                                "info": geninfo,
                                "animated": genanim,
                                "extra_data": gendatextra,
                                "final_frame": genfinalframe,
                                "prompt": recovery_prompt,
                                "models": [recovery_model],
                            }).encode()
                            # Publish the completed slot before clearing the active
                            # slot, so recovery-status never observes a gap between
                            # "running" and "complete" for a successful request.
                            with image_recovery_lock:
                                if recovery_genkey:
                                    lastgeneratedcachedpayload = completed_payload
                                    lastgeneratedcachedpayloadkey = recovery_genkey
                                if currgenimgkey == recovery_genkey:
                                    currgenimgkey = ''
                        else:
                            with image_recovery_lock:
                                if currgenimgkey == recovery_genkey:
                                    currgenimgkey = ''
                        if is_sdcpp_imggen:
                            completed = int(time.time() * 1000)
                            with image_recovery_lock:
                                cancelled = bool(sdcpp_current_job and sdcpp_current_job.get('cancel_requested'))
                                sdcpp_last_job = {
                                    'id': 'job_koboldcpp', 'kind': 'img_gen',
                                    'status': 'completed' if gendat else ('cancelled' if cancelled else 'failed'),
                                    'created': sdcpp_created, 'started': sdcpp_created,
                                    'completed': completed, 'queue_position': 0,
                                    'result': ({'output_format': 'png', 'images': [{'index': 0, 'b64_json': gendat}]}
                                               if gendat else None),
                                    'error': (None if gendat else {
                                        'code': 'cancelled' if cancelled else 'generation_failed',
                                        'message': 'job cancelled by client' if cancelled else 'image generation returned no result'}),
                                }
                                sdcpp_current_job = None
                            genresp = json.dumps({
                                'id': 'job_koboldcpp', 'kind': 'img_gen',
                                'status': sdcpp_last_job['status'], 'created': sdcpp_created,
                                'poll_url': '/sdcpp/v1/jobs/job_koboldcpp',
                            }).encode()
                        elif is_comfyui_imggen:
                            if gendat:
                                lastgeneratedcomfyimg = base64.b64decode(gendat)
                            else:
                                lastgeneratedcomfyimg = b''
                            genresp = (json.dumps({"prompt_id": "12345678-0000-0000-0000-000000000001","number": 0,"node_errors":{}}).encode())
                        elif is_oai_imggen:
                            response_size = genparams.get("size", f"{genparams.get('width', 1024)}x{genparams.get('height', 1024)}")
                            genresp = (json.dumps({"created":int(time.time()),"data":[{"b64_json":gendat}],"background":"opaque","output_format":"png","size":response_size,"quality":"medium"}).encode())
                        else:
                            genresp = (json.dumps({"images":[gendat],"parameters":{},"info":geninfo,"animated":genanim,"extra_data":gendatextra, "final_frame":genfinalframe}).encode())
                        if not keepalive_started:
                            self.send_response(202 if is_sdcpp_imggen else 200)
                            self.send_header('content-length', str(len(genresp)))
                            self.end_headers(content_type='application/json')
                        final_write_started = True
                        self._write_http_bytes(genresp)
                    except Exception as ex:
                        with image_recovery_lock:
                            if currgenimgkey == recovery_genkey:
                                currgenimgkey = ''
                            if is_sdcpp_imggen:
                                sdcpp_current_job = None
                                sdcpp_last_job = {
                                    'id': 'job_koboldcpp', 'kind': 'img_gen', 'status': 'failed',
                                    'created': sdcpp_created, 'started': sdcpp_created,
                                    'completed': int(time.time() * 1000), 'queue_position': 0,
                                    'result': None,
                                    'error': {'code': 'generation_failed', 'message': 'image generation failed'},
                                }
                        if keepalive_started and not final_write_started:
                            # Headers are already committed; finish with a JSON error.
                            try:
                                self._write_http_bytes(json.dumps({"detail": {"msg": "Image generation failed.", "type": "generation_error"}}).encode())
                            except OSError:
                                pass
                        utfprint(ex,1)
                        print("Generate Image: The response could not be sent, maybe connection was terminated?")
                        time.sleep(0.2) #short delay
                    return
                elif is_transcribe:
                    try:
                        global fullwhispermodelpath, has_audio_support
                        voice_name = genparams.get("voice", "")
                        if not genparams.get("audio_data", "") and voice_name:
                            voice_name = voice_name.strip() if isinstance(voice_name, str) else ""
                            voice_ext = os.path.splitext(voice_name)[1].lower()
                            voice_audio = voicebank.get(voice_name, "") if voice_name else ""
                            if voice_ext not in (".wav", ".mp3", ".flac") or not voice_audio:
                                genresp = json.dumps({"detail": {
                                    "msg": "The selected voice is not a WAV/MP3/FLAC file loaded from the TTS voices directory.",
                                    "type": "bad_input",
                                }}).encode()
                                self.send_response(400)
                                self.send_header('content-length', str(len(genresp)))
                                self.end_headers(content_type='application/json')
                                self._write_http_bytes(genresp)
                                return
                            if fullwhispermodelpath == "":
                                genresp = json.dumps({"detail": {
                                    "msg": "An audio transcription model is not currently available to transcribe the selected voice.",
                                    "type": "model_unavailable",
                                }}).encode()
                                self.send_response(503)
                                self.send_header('content-length', str(len(genresp)))
                                self.end_headers(content_type='application/json')
                                self._write_http_bytes(genresp)
                                return
                            genparams["audio_data"] = voice_audio
                        wants_timestamps = transcription_requests_timestamps(genparams)
                        if wants_timestamps and not args.transcribealigner:
                            genresp = json.dumps({"detail": {
                                "msg": "Timestamp output requires --transcribealigner with a supported forced-aligner GGUF.",
                                "type": "model_unavailable",
                            }}).encode()
                            self.send_response(400)
                            self.send_header('content-length', str(len(genresp)))
                            self.end_headers(content_type='application/json')
                            self._write_http_bytes(genresp)
                            return
                        transcription_result = None
                        if genparams.get("audio_data","") and fullwhispermodelpath=="" and has_audio_support: #if we have no whisper model but an audio-capable projector, use that instead
                            adapter_obj = {} if chatcompl_adapter is None else chatcompl_adapter
                            user_message_start = adapter_obj.get("user_start", "### Instruction:")
                            assistant_message_start = adapter_obj.get("assistant_start", "### Response:")
                            assistant_message_gen = adapter_obj.get("assistant_gen", assistant_message_start)
                            prompt = f"{user_message_start} Transcribe all speech in the audio.\n{assistant_message_gen}"
                            rawaudio = genparams.get("audio_data","").replace("data:audio/wav;base64,","")
                            temp_poll = {
                                "prompt": prompt,
                                "max_length":300,
                                "temperature":0.1,
                                "top_k":1,
                                "rep_pen":1,
                                "ban_eos_token":False,
                                "audio": [rawaudio]
                            }
                            temp_poll_result = generate(genparams=temp_poll)
                            transcription_result = {"status": 1, "text": temp_poll_result['text']}
                        else:
                            transcription_result = whisper_generate_result(genparams)
                        gendat = transcription_result.get("text", "")
                        if wants_timestamps and transcription_result.get("family") != "qwen3_asr":
                            genresp = json.dumps({"detail": {
                                "msg": "Word timestamps are currently supported only by Qwen3-ASR with --transcribealigner.",
                                "type": "unsupported_model",
                            }}).encode()
                            self.send_response(400)
                            self.send_header('content-length', str(len(genresp)))
                            self.end_headers(content_type='application/json')
                            self._write_http_bytes(genresp)
                            return
                        if transcription_result.get("status") != 1:
                            error_message = transcription_result.get("error", "Audio transcription failed.")
                            genresp = json.dumps({"detail": {
                                "msg": error_message,
                                "type": "generation_error",
                            }}).encode()
                            self.send_response(500)
                            self.send_header('content-length', str(len(genresp)))
                            self.end_headers(content_type='application/json')
                            self._write_http_bytes(genresp)
                            return
                        transcribe_response = {"text":gendat}
                        if wants_timestamps:
                            transcribe_response["words"] = transcription_result.get("words", [])
                        if clean_path.endswith('/api/extra/music/transcribe'):
                            transcribe_response["abc"] = gendat
                        genresp = json.dumps(transcribe_response).encode()
                        self.send_response(200)
                        self.send_header('content-length', str(len(genresp)))
                        self.end_headers(content_type='application/json')
                        self._write_http_bytes(genresp)
                    except Exception as ex:
                        utfprint(ex,1)
                        print("Transcribe: The response could not be sent, maybe connection was terminated?")
                        time.sleep(0.2) #short delay
                    return
                elif is_tts:
                    try:
                        gendat = tts_generate(genparams)
                        audio_data = b''
                        if gendat:
                            audio_data = base64.b64decode(gendat) # Decode the Base64 string into binary data
                        audio_ext, audio_content_type = get_audio_response_format(genparams, audio_data)
                        self.send_response(200)
                        self.send_header('content-length', str(len(audio_data)))  # Set content length
                        self.send_header('Content-Disposition', f'attachment; filename="output.{audio_ext}"')
                        self.end_headers(content_type=audio_content_type)
                        self._write_http_bytes(audio_data) # Write the binary audio data to the response
                    except Exception as ex:
                        utfprint(ex,1)
                        print("TTS: The response could not be sent, maybe connection was terminated?")
                        time.sleep(0.2) #short delay
                    return
                elif is_embeddings:
                    try:
                        modelNameToReturn = friendlyembeddingsmodelname
                        if autoswapmode and embedName is not None:
                            modelNameToReturn = embedName
                        gendat = embeddings_generate(genparams)
                        if is_ollama_embeddings:
                            genresp = (json.dumps({"model":modelNameToReturn,"embeddings":gendat["data"],"total_duration":1,"load_duration":1,"prompt_eval_count":gendat["count"]}).encode())
                        else:
                            outdatas = []
                            odidx = 0
                            for od in gendat["data"]:
                                if genparams.get("encoding_format", "")=="base64":
                                    binary_data = struct.pack('<' + 'f' * len(od), *od)
                                    b64_string = base64.b64encode(binary_data).decode('utf-8')
                                    outdatas.append({"object":"embedding","index":odidx,"embedding":b64_string})
                                else:
                                    outdatas.append({"object":"embedding","index":odidx,"embedding":od})
                                odidx += 1
                            genresp = (json.dumps({"object":"list","data":outdatas,"model":modelNameToReturn,"usage":{"prompt_tokens":gendat["count"],"total_tokens":gendat["count"]}}).encode())
                        self.send_response(200)
                        self.send_header('content-length', str(len(genresp)))
                        self.end_headers(content_type='application/json')
                        self._write_http_bytes(genresp)
                    except Exception as ex:
                        utfprint(ex,1)
                        print("Create Embeddings: The response could not be sent, maybe connection was terminated?")
                        time.sleep(0.2) #short delay
                    return
                elif is_music_codes:
                    try:
                        gendat = music_generate_codes(genparams)
                        genresp = (json.dumps({"error":"music code generation failed"}).encode())
                        if gendat:
                            genresp = gendat.encode()
                        self.send_response(200)
                        self.send_header('content-length', str(len(genresp)))
                        self.end_headers(content_type='application/json')
                        self._write_http_bytes(genresp)
                    except Exception as ex:
                        utfprint(ex,1)
                        print("Music Gen Codes: The response could not be sent, maybe connection was terminated?")
                        time.sleep(0.2) #short delay
                    return
                elif is_music_audio:
                    try:
                        gendat = music_generate_audio(genparams)
                        audio_data = b''
                        if gendat:
                            audio_data = base64.b64decode(gendat) # Decode the Base64 string into binary data
                        audio_ext, audio_content_type = get_audio_response_format(genparams, audio_data)
                        self.send_response(200)
                        self.send_header('content-length', str(len(audio_data)))  # Set content length
                        self.send_header('Content-Disposition', f'attachment; filename="output.{audio_ext}"')
                        self.end_headers(content_type=audio_content_type)
                        self._write_http_bytes(audio_data) # Write the binary audio data to the response
                    except Exception as ex:
                        utfprint(ex,1)
                        print("Music Gen Audio: The response could not be sent, maybe connection was terminated?")
                        time.sleep(0.2) #short delay
                    return

        finally:
            if pre_registered_recovery_genkey:
                generation_recovery_store.fail_if_queued(
                    pre_registered_recovery_genkey,
                    "The streaming request exited before model generation started.",
                )
            time.sleep(0.05)
            with batched_cond:
                # Rejected requests must preserve the router's wake signal.
                if accepted_request:
                    global_memory["last_active_timestamp"] = datetime.now()
                    global_memory["triggered_sleeping"] = False
                global_memory["active_requests"] -= 1
            if is_batchable_req:
                with batched_cond:
                    batched_request_runner_count -= 1
                    batched_cond.notify_all()
            else:
                modelbusy.release()

        self.send_response(404)
        self.end_headers(content_type='text/html')


    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers(content_type='text/html')

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers(content_type='text/html')

    def end_headers(self, content_type=None):
        origin = getattr(self, 'headers', {}).get('Origin')
        if origin:
            self.send_header('access-control-allow-origin', origin)
            self.send_header('access-control-allow-credentials', 'true')
            self.send_header('vary', 'Origin')
        else:
            self.send_header('access-control-allow-origin', '*')
        self.send_header('access-control-allow-methods', '*')
        self.send_header('access-control-allow-headers', '*, Accept, Content-Type, Content-Length, Content-Encoding, Cache-Control, Accept-Encoding, X-CSRF-Token, Client-Agent, X-Fields, Content-Type, Authorization, X-Requested-With, X-HTTP-Method-Override, apikey, genkey, X-KoboldCpp-Stream-Write-Retries, X-KoboldCpp-Focus-ID')
        self.send_header('access-control-allow-private-network', 'true')
        self.send_header("cache-control", "no-store")
        if content_type is not None:
            self.send_header('content-type', content_type)
        return super(KcppServerRequestHandler, self).end_headers()

def RunServerMultiThreaded(addr, port, server_handler, on_ready=None):
    global exitcounter, sslvalid, global_memory, num_server_threads
    if is_port_in_use(port):
        print(f"Warning: Port {port} already appears to be in use by another program.")

    ipv4_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ipv4_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ipv6_sock = None
    if is_ipv6_supported():
        ipv6_sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        ipv6_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        ipv6_sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)

    if args.ssl and sslvalid and not args.routermode: #if routermode, ssl is already offloaded
        context = create_server_ssl_context(args.ssl)
        ipv4_sock = context.wrap_socket(ipv4_sock, server_side=True)
        if ipv6_sock:
            ipv6_sock = context.wrap_socket(ipv6_sock, server_side=True)

    try:
        ipv4_sock.bind((addr, port))
        ipv4_sock.listen(num_server_threads)
    except Exception:
        ipv4_sock = None
        print("IPv4 Socket Failed to Bind.")

    if ipv6_sock:
        try:
            ipv6_sock.bind((addr, port))
            ipv6_sock.listen(num_server_threads)
        except Exception:
            ipv6_sock = None
            print("IPv6 Socket Failed to Bind. IPv6 will be unavailable.")

    class Thread(threading.Thread):
        def __init__(self, i):
            threading.Thread.__init__(self)
            self.i = i
            self.daemon = True
            self.start()

        def run(self):
            global exitcounter
            handler = server_handler(addr, port)
            with http.server.HTTPServer((addr, port), handler, False) as self.httpd:
                try:
                    if ipv4_sock and ipv6_sock:
                        self.httpd.socket = ipv4_sock if self.i < (num_server_threads/2) else ipv6_sock
                    elif ipv6_sock:
                        self.httpd.socket = ipv6_sock
                    elif ipv4_sock:
                        self.httpd.socket = ipv4_sock
                    else:
                        print("ERROR: Both IPv4 and IPv6 cannot bind. Server features will not work.")
                        return

                    self.httpd.server_bind = self.server_close = lambda self: None
                    self.httpd.serve_forever()
                except (KeyboardInterrupt,SystemExit):
                    exitcounter = 999
                    self.httpd.server_close()
                    sys.exit(0)
                finally:
                    exitcounter = 999
                    self.httpd.server_close()
                    os._exit(0)
        def stop(self):
            global exitcounter
            exitcounter = 999
            self.httpd.server_close()

    if not ipv4_sock and not ipv6_sock:
        raise OSError("Cannot start the server: no socket could bind.")

    threadArr = []
    for i in range(num_server_threads):
        threadArr.append(Thread(i))
    try:
        if on_ready:
            on_ready()
        while 1:
            time.sleep(10)
    except (KeyboardInterrupt,SystemExit) as exc:
        exitcounter = 999
        for i in range(num_server_threads):
            try:
                threadArr[i].stop()
            except Exception:
                continue
        sys.exit(exc.code if isinstance(exc, SystemExit) else 0)

# Based on https://github.com/mathgeniuszach/xdialog/blob/main/xdialog/zenity_dialogs.py - MIT license | - Expanded version by Henk717
def zenity(filetypes=None, initialdir="", initialfile="", multiple=False, **kwargs) -> Tuple[int, object]:
    global zenity_recent_dir, zenity_permitted

    if not zenity_permitted:
        raise Exception("Zenity disabled, attempting to use TK GUI.")
    if sys.platform != "linux":
        raise Exception("Zenity GUI is only usable on Linux, attempting to use TK GUI.")
    zenity_bin = shutil.which("yad")
    using_yad = True
    if not zenity_bin:
        zenity_bin = shutil.which("zenity")
        using_yad = False
    if not zenity_bin:
        using_yad = False
        raise Exception("Zenity not present, falling back to TK GUI.")

    def zenity_clean(txt: str):
        return txt.replace("\\", "\\\\").replace("$", "\\$").replace("!", "\\!").replace("*", "\\*")\
        .replace("?", "\\?").replace("&", "&amp;").replace("|", "&#124;").replace("<", "&lt;").replace(">", "&gt;")\
        .replace("(", "\\(").replace(")", "\\)").replace("[", "\\[").replace("]", "\\]").replace("{", "\\{").replace("}", "\\}")

    def zenity_sanity_check(zenity_bin): #make sure zenity is sane
        try: # Run `zenity --help` and pipe to grep
            sc_clean_env = os.environ.copy()
            sc_clean_env.pop("LD_LIBRARY_PATH", None)
            sc_clean_env["PATH"] = "/usr/bin:/bin"
            scargs = ['/usr/bin/env', zenity_bin, '--help']
            result = subprocess.run(scargs, env=sc_clean_env, capture_output=True, text=True, encoding="utf-8", timeout=10)

            if result.returncode == 0 and "--file" in result.stdout:
                return True
            else:
                utfprint(f"Zenity/YAD sanity check failed - ReturnCode={result.returncode}",0)
                return False
        except FileNotFoundError:
            utfprint(f"Zenity/YAD sanity check failed - {zenity_bin} not found",0)
            return False

    if not zenity_sanity_check(zenity_bin):
        raise Exception("Zenity not working correctly, falling back to TK GUI.")

    # Build args based on keywords
    args = ['/usr/bin/env', zenity_bin, ('--file' if using_yad else '--file-selection')]
    for k, v in kwargs.items():
        if v is True:
            args.append(f'--{k.replace("_", "-").strip("-")}')
        elif isinstance(v, str):
            cv = zenity_clean(v) if k != "title" else v
            args.append(f'--{k.replace("_", "-").strip("-")}={cv}')

    # Build filetypes specially if specified
    if filetypes:
        for name, globs in filetypes:
            if name:
                globlist = globs.split()
                args.append(f'--file-filter={name.replace("|", "")} ({", ".join(t for t in globlist)})|{globs}')

    # Default filename and folder
    if initialdir is None:
        initialdir=zenity_recent_dir
    if initialfile is None:
        initialfile=""
    initialpath = os.path.join(initialdir, initialfile)
    args.append(f'--filename={initialpath}')

    if multiple:
        args.append("--multiple")
        args.append("--separator=|")

    clean_env = os.environ.copy()
    clean_env.pop("LD_LIBRARY_PATH", None)
    clean_env["PATH"] = "/usr/bin:/bin"

    procres = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=clean_env,
        check=False
    )
    result = procres.stdout.decode('utf-8').strip()
    if procres.returncode==0 and result:
        directory = result
        if multiple:
            result = tuple(result.split("|"))
            directory = result[0]
        if not os.path.isdir(directory):
            directory = os.path.dirname(directory)
        zenity_recent_dir = directory
    return (procres.returncode, result)

# note: In this section we wrap around file dialogues to allow for zenity
def zentk_askopenfilename(**options):
    try:
        result = zenity(filetypes=options.get("filetypes"), initialdir=options.get("initialdir"), multiple=False, title=options.get("title"))[1]
        if result and not os.path.isfile(result):
            print("A folder was selected while we need a file, ignoring selection.")
            return ''
    except Exception:
        from tkinter.filedialog import askopenfilename
        result = askopenfilename(**options)
    return result

def zentk_askopenfilenames(**options):
    try:
        result = zenity(filetypes=options.get("filetypes"), initialdir=options.get("initialdir"), multiple=True, title=options.get("title"))[1]
        for itm in result:
            if itm and not os.path.isfile(itm):
                print("A folder was selected while we need a file, ignoring selection.")
                return ''
    except Exception:
        from tkinter.filedialog import askopenfilenames
        result = askopenfilenames(**options)
    return result

def zentk_askdirectory(**options):
    try:
        result = zenity(initialdir=options.get("initialdir"), multiple=False, title=options.get("title"), directory=True)[1]
    except Exception:
        from tkinter.filedialog import askdirectory
        result = askdirectory(**options)
    return result

def zentk_asksaveasfilename(**options):
    try:
        result = zenity(filetypes=options.get("filetypes"), initialdir=options.get("initialdir"), initialfile=options.get("initialfile"), multiple=False, title=options.get("title"), save=True)[1]
    except Exception:
        from tkinter.filedialog import asksaveasfilename
        result = asksaveasfilename(**options)
    return result
### End of MIT license

def save_config_dict(filename, savdict, template):
    filenamestr = str(filename).strip()
    if not filenamestr.endswith(".kcpps") and not template:
        filenamestr += ".kcpps"
    if not filenamestr.endswith(".kcppt") and template:
        filenamestr += ".kcppt"
    do_not_save = {'agent_api_key', 'agent_base_url', 'allow_config_onready', 'analyze', 'config', 'exportconfig', 'exporttemplate', 'run_bundled_agent', 'testmemory', 'unpack', 'version'} | deprecated_keys
    filtered = {k: v for k, v in savdict.items() if k not in do_not_save}
    if 'gendefaults' in filtered:
        gendefaults = parse_json_object(filtered['gendefaults'], 'gendefaults')
        if isinstance(gendefaults, dict):
            filtered['gendefaults'] = gendefaults
        # keep it as-is if it's a broken string
    with open(filenamestr, 'w') as file:
        file.write(json.dumps(filtered,indent=2))
    return filenamestr

splitmode_choices = ['layer','row','tensor']
def splitmode_choices_to_int(value): #layer=1, row=2, tensor=3
    if value=='layer':
        return 1
    elif value=='row':
        print("!!!\nWARNING: split mode row was removed! Using tensor split instead!\n!!!")
        return 3
    elif value=='tensor':
        return 3
    return 1

# note: customtkinter-5.2.0
def show_gui():
    global using_gui_launcher
    using_gui_launcher = True

    #check for potential scaling issues
    def get_problematic_scaler():
        if sys.platform != "linux":
            return False
        xdg_curr_desk = os.environ.get("XDG_CURRENT_DESKTOP")
        if xdg_curr_desk and ("KDE" in xdg_curr_desk or "GNOME" in xdg_curr_desk or "Cinnamon" in xdg_curr_desk): # broad spectrum dpi handler
            dpi = 0
            try:
                output = subprocess.check_output(["xrdb", "-query"], text=True).strip()
                if output:
                    for line in output.splitlines():
                        if line.startswith("Xft.dpi:"):
                            dpi = float(line.split(":")[1].strip())
                            break
            except Exception:
                pass
            if dpi > 100:
                return True

        import xml.etree.ElementTree as ET
        from pathlib import Path
        fractional_enabled = False # Check if fractional scaling is enabled
        try:
            features = subprocess.check_output(
                ["gsettings", "get", "org.gnome.mutter", "experimental-features"],
                text=True
            ).strip()
            fractional_enabled = "scale-monitor-framebuffer" in features
        except Exception:
            return False
        xml_path = Path.home() / ".config" / "monitors.xml"
        if not xml_path.exists(): #monitors.xml not found. if we have fractional scaling on gnome, just trigger the fallback
            if fractional_enabled and "GNOME" in os.environ.get("XDG_CURRENT_DESKTOP") and os.environ.get("XDG_SESSION_TYPE") == "wayland":
                return True
            return False
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            configs = root.findall(".//configuration")
            if not configs:
                return False
            logical_confs = [c for c in configs if c.findtext(".//layoutmode") == "logical"]
            physical_confs = [c for c in configs if c.findtext(".//layoutmode") == "physical"]
            if fractional_enabled and logical_confs:
                chosen_conf = logical_confs[-1]
            elif not fractional_enabled and physical_confs:
                chosen_conf = physical_confs[-1]
            else:
                chosen_conf = configs[-1]
            scales = [float(s.text) for s in chosen_conf.findall(".//scale") if s.text]
            if scales:
                return max(scales)>1.0
        except Exception:
            pass
        return False

    corrupt_scaler = get_problematic_scaler()

    # if args received, launch
    if len(sys.argv) != 1 and not args.showgui:
        import tkinter as tk
        root = tk.Tk() #we dont want the useless window to be visible, but we want it in taskbar
        root.attributes("-alpha", 0)
        args.model_param = zentk_askopenfilename(title="Select ggml model .bin or .gguf file or .kcpps config")
        root.withdraw()
        root.destroy()
        if args.model_param and args.model_param!="" and (args.model_param.lower().endswith('.kcpps') or args.model_param.lower().endswith('.kcppt') or args.model_param.lower().endswith('.kcpps?download=true') or args.model_param.lower().endswith('.kcppt?download=true')):
            dlfile = download_model_from_url(args.model_param,[".kcpps",".kcppt"]) # maybe download from url
            if dlfile:
                args.model_param = dlfile
            load_config_cli(args.model_param)
        if not has_valid_model():
            global exitcounter
            exitcounter = 999
            exit_with_error(2,"No gguf model or kcpps file was selected. Exiting.")
        return

    #dummy line to get darkdetect imported in pyinstaller
    try:
        import darkdetect as darkdt
        darkdt.isDark()
        pass
    except Exception:
        pass

    import customtkinter as ctk
    nextstate = 0 #0=exit, 1=launch
    original_windowwidth = int(590)
    original_windowheight = int(590)
    windowwidth = original_windowwidth
    windowheight = original_windowheight
    ctk.set_appearance_mode("dark")
    ctk.deactivate_automatic_dpi_awareness()
    root = ctk.CTk(fg_color="#2b2b2b")
    if corrupt_scaler:
        print("Adjusting tk scaling to try and fix scaling issues...")
        root.tk.call('tk','scaling', 2.25)
    root.geometry(str(windowwidth) + "x" + str(windowheight))
    root.title(f"KoboldCpp v{KcppVersion}")

    gtooltip_box = None
    gtooltip_label = None

    window_reference_width = None
    window_reference_height = None
    previous_event_width = None
    previous_event_height = None
    resizing = False
    resizing_id1 = None
    resizing_id2 = None
    def clearesizing():
        nonlocal resizing, resizing_id1
        resizing = False
        resizing_id1 = None
    def actually_resize(windowwidth,windowheight,lastpos,smallratio):
        nonlocal gtooltip_box, gtooltip_label
        root.geometry(str(windowwidth) + "x" + str(windowheight) + str(lastpos))
        ctk.set_widget_scaling(smallratio)
        if gtooltip_box:
            gtooltip_box.destroy()
            gtooltip_box = None
            gtooltip_label = None
        update_runmode_gui()
        togglerope(1,1,1)
        toggleflashattn(1,1,1)
        togglectxshift(1,1,1)
        togglesmartcache(1,1,1)
        togglehorde(1,1,1)
        togglebeavernet(1,1,1)
        toggletaesd(1,1,1)
        togglesdlora(1,1,1)
        togglejinja(1,1,1)
        toggleadmin(1,1,1)
        tabbuttonaction(tabnames[curr_tab_idx])
        pass
    def on_resize(event):
        nonlocal resizing, resizing_id1, resizing_id2
        if not event.widget.master and event.widget == root:
            nonlocal window_reference_width, window_reference_height, previous_event_width,previous_event_height
            if resizing:
                previous_event_width = event.width
                previous_event_height = event.height
                return
            if not window_reference_width and not window_reference_height:
                window_reference_width = event.width
                window_reference_height = event.height
                previous_event_width = window_reference_width
                previous_event_height = window_reference_height
            else:
                new_width = event.width
                new_height = event.height
                incr_w = new_width/window_reference_width
                incr_h = new_height/window_reference_height
                smallratio = min(incr_w,incr_h)
                smallratio = round(smallratio,2)
                if new_width != previous_event_width or new_height!=previous_event_height:
                    resizing = True
                    lastpos = root.geometry()
                    lparr = lastpos.split('+', 1)
                    lastpos = ("+"+str(lparr[1])) if (len(lparr)==2) else ""
                    previous_event_width = new_width
                    previous_event_height = new_height
                    windowwidth = math.floor(original_windowwidth*smallratio)
                    windowwidth = max(256, min(1024, windowwidth))
                    windowheight = math.floor(original_windowheight*smallratio)
                    windowheight = max(256, min(1024, windowheight))
                    if resizing_id2:
                        root.after_cancel(resizing_id2)
                        resizing_id2 = None
                    resizing_id2 = root.after(100, lambda: actually_resize(windowwidth,windowheight,lastpos,smallratio))
                    if resizing_id1:
                        root.after_cancel(resizing_id1)
                        resizing_id1 = None
                    resizing_id1 = root.after(5, clearesizing)

    if sys.platform=="darwin":
        root.resizable(False,False)
    else:
        root.resizable(True,True)
        root.bind("<Configure>", on_resize)
    kcpp_exporting_template = False

    # trigger empty tooltip then remove it
    def show_tooltip(event, tooltip_text=None):
        nonlocal gtooltip_box, gtooltip_label
        if not gtooltip_box and not gtooltip_label:
            gtooltip_box = ctk.CTkToplevel(root)
            gtooltip_box.configure(fg_color="#ffffe0")
            gtooltip_box.withdraw()
            gtooltip_box.overrideredirect(True)
            gtooltip_label = ctk.CTkLabel(gtooltip_box, text=tooltip_text, text_color="#000000", fg_color="#ffffe0")
            gtooltip_label.pack(expand=True, ipadx=2, ipady=1)
        else:
            gtooltip_label.configure(text=tooltip_text)

        gtooltip_box.update_idletasks()
        x, y = root.winfo_pointerxy()
        gtooltip_box.wm_geometry(f"+{x + 10}+{y + 10}")
        gtooltip_box.deiconify()

    def hide_tooltip(event):
        nonlocal gtooltip_box
        if gtooltip_box:
            gtooltip_box.withdraw()
    show_tooltip(None,"") #initialize tooltip objects
    hide_tooltip(None)

    default_threads = get_default_threads()

    tabs = ctk.CTkFrame(root, corner_radius = 0, width=windowwidth, height=windowheight-50)
    tabs.grid(row=0, stick="nsew")
    tabnames= ["Quick Launch", "Hardware", "Context", "Loaded Files", "Network", "Online Worker","Image Gen","Audio","Agent","Admin","Extra"]
    navbuttons = {}
    navbuttonframe = ctk.CTkFrame(tabs, width=int(104), height=int(tabs.cget("height")))
    navbuttonframe.grid(row=0, column=0, padx=2,pady=2)
    navbuttonframe.grid_propagate(False)

    tabcontentframe = ctk.CTkFrame(tabs, width=windowwidth - int(navbuttonframe.cget("width")), height=int(tabs.cget("height")),fg_color="transparent")
    tabcontentframe.grid(row=0, column=1, sticky="nsew", padx=2, pady=2)
    tabcontentframe.grid_propagate(False)

    tabcontent = {}
    # slider data
    batchsize_values = ["-1","16","32","64","128","256","512","1024","2048","4096"]
    batchsize_text = ["Don't Batch","16","32","64","128","256","512","1024","2048","4096"]
    ubatchsize_text = ["Match Batch Size","16","32","64","128","256","512","1024","2048","4096"]
    contextsize_text = ["256", "512", "1024", "2048", "3072", "4096", "5120", "6144", "7168", "8192", "9216", "10240", "11264", "12288", "13312", "14336", "15360", "16384", "18432", "20480", "22528", "24576", "26624", "28672", "30720", "32768", "36864", "40960", "45056", "49152", "53248", "57344", "61440", "65536", "73728", "81920", "90112", "98304", "106496", "114688", "122880", "131072", "147456", "163840", "180224", "196608", "212992", "229376", "245760", "262144" ]
    default_contextsize_index = contextsize_text.index(str(default_maxctx))
    quantkv_text = ["f16","bf16","q8_0","q5_1","q4_0"]

    if not any(runopts):
        exitcounter = 999
        exit_with_error(2,"KoboldCPP couldn't locate any backends to use (i.e Default, Vulkan, CUDA).\n\nTo use the program, please run the 'make' command from the directory.","No Backends Available!")

    # Vars - should be in scope to be used by multiple widgets
    gpulayers_var = ctk.StringVar(value="-1")
    threads_var = ctk.StringVar(value=str(default_threads))
    runopts_var = ctk.StringVar()
    gpu_choice_var = ctk.StringVar(value="0")
    autofit_padding_var = ctk.StringVar(value=str(default_autofit_padding))

    launchbrowser = ctk.IntVar(value=1)
    highpriority = ctk.IntVar()
    usemmap = ctk.IntVar(value=0)
    usemlock = ctk.IntVar()
    usedirectio = ctk.IntVar()
    debugmode = ctk.IntVar()
    keepforeground = ctk.IntVar()
    terminalonly = ctk.IntVar()
    quietmode = ctk.IntVar(value=0)
    nocertifymode = ctk.IntVar(value=0)

    lowvram_var = ctk.IntVar()
    no_op_offload_var = ctk.IntVar()
    mmq_var = ctk.IntVar(value=1)
    quantkv_var = ctk.IntVar(value=0)
    blas_threads_var = ctk.StringVar()
    blas_size_var = ctk.IntVar()
    ubatch_size_var = ctk.IntVar()
    autofit_var = ctk.IntVar()
    tensor_split_str_vars = ctk.StringVar(value="")
    splitmode_var = ctk.StringVar(value=splitmode_choices[0])
    maingpu_var = ctk.StringVar(value="-1")
    deviceoverride_var = ctk.StringVar(value="")

    # Vulkan Flash Attention tuning. These values are stored in .kcpps configs.
    vk_fa_max_kv_per_split_var = ctk.StringVar(value="4096")
    vk_fa_min_query_rows_var = ctk.StringVar(value="64")
    vk_fa_submit_each_split_var = ctk.IntVar(value=1)
    vk_fa_diagnostics_var = ctk.IntVar(value=0)

    contextshift_var = ctk.IntVar(value=1)
    fastforward_var = ctk.IntVar(value=1)
    swa_var = ctk.IntVar(value=1)
    swa_padding_var = ctk.StringVar(value=str(swa_padding_default))
    smartcache_var = ctk.IntVar(value=0)
    smartcacheslots_var = ctk.StringVar(value=str(savestate_limit_default))
    remotetunnel_var = ctk.IntVar(value=0)
    smartcontext_var = ctk.IntVar()
    flashattention_var = ctk.IntVar(value=1)
    context_var = ctk.IntVar()
    customrope_var = ctk.IntVar()
    manualrope_var = ctk.IntVar()
    customrope_scale = ctk.StringVar(value="1.0")
    customrope_base = ctk.StringVar(value="10000")
    customrope_nativectx = ctk.StringVar(value=str(default_native_ctx))
    chatcompletionsadapter_var = ctk.StringVar(value="AutoGuess")
    jinjatemplate_var = ctk.StringVar()
    jinja_var = ctk.IntVar(value=0)
    jinja_kwargs_var = ctk.StringVar()
    jinja_think_var = ctk.StringVar(value="default")
    think_effort_var = ctk.StringVar(value="default")
    moeexperts_var = ctk.StringVar(value=str(-1))
    moecpu_var = ctk.StringVar(value=str(0))
    lazy_mode_var = ctk.StringVar(value="auto")
    moe_cache_mib_var = ctk.StringVar(value="0")
    ffncpu_var = ctk.StringVar(value=str(0))
    defaultgenamt_var = ctk.StringVar(value=str(default_genlen))
    genlimit_var = ctk.StringVar(value=str(0))
    nobostoken_var = ctk.IntVar(value=0)
    override_kv_var = ctk.StringVar(value="")
    override_tensors_var = ctk.StringVar(value="")
    enableguidance_var = ctk.IntVar(value=0)

    model_var = ctk.StringVar()
    lora_var = ctk.StringVar()
    loramult_var = ctk.StringVar(value="1.0")
    preloadstory_var = ctk.StringVar()
    savedatafile_var = ctk.StringVar()
    mcpfile_var = ctk.StringVar()
    mmproj_var = ctk.StringVar()
    mmprojcpu_var = ctk.IntVar(value=0)
    visionmaxres_var = ctk.StringVar(value=str(default_visionmaxres))
    vision_min_tokens_var = ctk.StringVar(value="-1")
    vision_max_tokens_var = ctk.StringVar(value="-1")
    draftmodel_var = ctk.StringVar()
    draftamount_var = ctk.StringVar(value=str(default_draft_amount))
    draftgpulayers_var = ctk.StringVar(value=str(999))
    draftgpusplit_str_vars = ctk.StringVar(value="")
    usemtp_var = ctk.IntVar(value=0)
    nomodel = ctk.IntVar(value=0)
    download_dir_var = ctk.StringVar()

    port_var = ctk.StringVar(value=defaultport)
    host_var = ctk.StringVar(value="")
    queuelimit_var = ctk.StringVar(value=str(queue_concurrent_limit))
    multiplayer_var = ctk.IntVar(value=has_multiplayer)
    websearch_var = ctk.IntVar(value=0)
    horde_name_var = ctk.StringVar(value="koboldcpp")
    horde_gen_var = ctk.StringVar(value=maxhordelen)
    horde_context_var = ctk.StringVar(value=maxhordectx)
    horde_apikey_var = ctk.StringVar(value="")
    horde_workername_var = ctk.StringVar(value="")
    usehorde_var = ctk.IntVar()
    beavernet_apikey_var = ctk.StringVar(value="")
    usebeavernet_var = ctk.IntVar()
    ssl_cert_var = ctk.StringVar()
    ssl_key_var = ctk.StringVar()
    password_var = ctk.StringVar()
    maxrequestsize_var = ctk.StringVar(value=str(32))
    ratelimit_var = ctk.StringVar(value=str(0))
    reqtimeout_var = ctk.StringVar(value=str(default_reqtimeout))
    parallel_requests_var = ctk.StringVar(value=str(1))
    parallel_total_context_var = ctk.StringVar(value="")
    rpcmode_var =  ctk.StringVar(value=str("disabled"))
    rpcendpoints_var = ctk.StringVar(value="")
    rpc_host_var = ctk.StringVar(value="0.0.0.0")
    rpc_port_var = ctk.StringVar(value=str(default_rpc_port))
    rpc_device_var = ctk.StringVar()
    rpc_cache_dir_var = ctk.StringVar()

    sd_model_var = ctk.StringVar()
    sd_lora_var = ctk.StringVar()
    sd_loramult_var = ctk.StringVar(value="1.0")
    sd_vae_var = ctk.StringVar()
    sd_audio_vae_var = ctk.StringVar()
    sd_llm_var = ctk.StringVar()
    sd_clip1_var = ctk.StringVar()
    sd_clip2_var = ctk.StringVar()
    sd_photomaker_var = ctk.StringVar()
    sd_upscaler_var = ctk.StringVar()
    sd_flash_attention_var = ctk.IntVar(value=0)
    sd_offload_cpu_var = ctk.IntVar(value=0)
    sd_vae_device_var = ctk.StringVar(value="main")
    sd_clip_device_var = ctk.StringVar(value="CPU")
    sd_runtime_loras_var = ctk.IntVar(value=0)
    sd_vaeauto_var = ctk.IntVar(value=0)
    sd_tiled_vae_var = ctk.StringVar(value=str(default_vae_tile_threshold))
    sd_convdirect_var = ctk.StringVar(value=str(sd_convdirect_choices[0]))
    sd_clamped_var = ctk.StringVar(value="0")
    sd_clamped_soft_var = ctk.StringVar(value="0")
    sd_threads_var = ctk.StringVar(value=str(default_threads))
    sd_quant_var = ctk.StringVar(value=sd_quant_choices[0])
    sd_main_gpu_var = ctk.StringVar(value="main")
    sd_vram_limit_var = ctk.StringVar(value="")

    gen_defaults_var = ctk.StringVar()
    gen_defaults_overwrite_var = ctk.IntVar(value=0)

    whisper_model_var = ctk.StringVar()
    transcribe_aligner_var = ctk.StringVar()
    tts_model_var = ctk.StringVar()
    wavtokenizer_var = ctk.StringVar()
    ttsgpu_var = ctk.IntVar(value=0)
    tts_threads_var = ctk.StringVar(value=str(default_threads))
    ttsmaxlen_var = ctk.StringVar(value=str(default_ttsmaxlen))
    tts_dir_var = ctk.StringVar()

    musicllm_var = ctk.StringVar()
    musicembeddings_var = ctk.StringVar()
    musicdiffusion_var = ctk.StringVar()
    musicvae_var = ctk.StringVar()
    musiclowvram_var = ctk.IntVar(value=0)

    embeddings_model_var = ctk.StringVar()
    embeddings_ctx_var = ctk.StringVar(value=str(default_embeddingsmaxctx))
    embeddings_gpu_var = ctk.IntVar(value=0)

    admin_var = ctk.IntVar(value=0)
    agent_var = ctk.IntVar(value=1 if args.agent else 0)
    agent_load_var = ctk.StringVar(value=args.agentload)
    admin_dir_var = ctk.StringVar()
    baseconfig_var = ctk.StringVar()
    admin_password_var = ctk.StringVar()
    singleinstance_var = ctk.IntVar(value=0)
    router_mode_var = ctk.IntVar(value=0)
    autoswap_mode_var = ctk.IntVar(value=0)
    autoswap_threshold_var = ctk.StringVar(value=str(default_autoswap_threshold))
    admin_unload_timeout_var = ctk.StringVar(value=str(0))

    nozenity_var = ctk.IntVar(value=0)

    curr_tab_idx = 0

    def tabbuttonaction(name):
        nonlocal curr_tab_idx
        idx = 0
        for t in tabcontent:
            if name == t:
                tabcontent[t].grid(row=0, column=0)
                navbuttons[t].configure(fg_color="#6f727b")
                curr_tab_idx = idx
            else:
                tabcontent[t].grid_remove()
                navbuttons[t].configure(fg_color="transparent")
            idx += 1

    # Dynamically create tabs + buttons based on values of [tabnames]
    for idx, name in enumerate(tabnames):
        tabcontent[name] = ctk.CTkFrame(tabcontentframe, width=int(tabcontentframe.cget("width")), height=int(tabcontentframe.cget("height")), fg_color="transparent")
        tabcontent[name].grid_propagate(False)
        if idx == 0:
            tabcontent[name].grid(row=idx, sticky="nsew")
        ctk.CTkLabel(tabcontent[name], text= name, font=ctk.CTkFont(None, 14, 'bold')).grid(row=0, padx=12, pady = 5, stick='nw')

        navbuttons[name] = ctk.CTkButton(navbuttonframe, text=name, width = 100, corner_radius=0 , command = lambda d=name:tabbuttonaction(d), hover_color="#868a94" )
        navbuttons[name].grid(row=idx)

    tabbuttonaction(tabnames[0])
    # Quick Launch Tab
    quick_tab = tabcontent["Quick Launch"]

    # helper functions
    def makecheckbox(parent, text, variable=None, row=0, column=0, command=None, padx=8,tooltiptxt=""):
        temp = ctk.CTkCheckBox(parent, text=text,variable=variable, onvalue=1, offvalue=0)
        if command is not None and variable is not None:
            variable.trace_add("write", command)
        temp.grid(row=row,column=column, padx=padx, pady=1, stick="nw")
        if tooltiptxt!="":
            temp.bind("<Enter>", lambda event: show_tooltip(event, tooltiptxt))
            temp.bind("<Leave>", hide_tooltip)
        return temp

    def makelabelcombobox(parent, text, variable=None, row=0, width=50, command=None, padx=8,tooltiptxt="", values=[], labelpadx=8):
        label = makelabel(parent, text, row, 0, tooltiptxt, padx=labelpadx)
        combo = ctk.CTkComboBox(parent, variable=variable, width=width, values=values, state="readonly")
        if command is not None and variable is not None:
            variable.trace_add("write", command)
        combo.grid(row=row,column=0, padx=padx, sticky="nw")
        if tooltiptxt!="":
            combo.bind("<Enter>", lambda event: show_tooltip(event, tooltiptxt))
            combo.bind("<Leave>", hide_tooltip)
        return combo, label

    def makelabel(parent, text, row, column=0, tooltiptxt="", columnspan=1, padx=8):
        temp = ctk.CTkLabel(parent, text=text)
        temp.grid(row=row, column=column, padx=padx, pady=1, stick="nw", columnspan=columnspan)
        if tooltiptxt!="":
            temp.bind("<Enter>", lambda event: show_tooltip(event, tooltiptxt))
            temp.bind("<Leave>", hide_tooltip)
        return temp

    def makehyperlink(parent, text, url, row, column=0, columnspan=1):
        link = ctk.CTkLabel(parent, text=text, text_color="#3B8ED0", font=ctk.CTkFont(underline=True), cursor="hand2")
        link.grid(row=row, column=column, columnspan=columnspan, padx=8, pady=1, sticky="nw")
        link.bind("<Button-1>", lambda event: LaunchWebbrowser(url, f"Could not open {url} in a browser."))
        return link

    def makeslider(parent, label, options, var, row=0, width=160, height=12, set=0, tooltip=""):
        slider_row = ctk.CTkFrame(parent, fg_color="transparent")
        slider_row.grid(row=row, column=0, columnspan=2, padx=8, sticky="w")
        titleLabel = ctk.CTkLabel(slider_row, text=label)
        titleLabel.grid(row=0, column=0, padx=(0, 8), sticky="w")
        if tooltip:
            titleLabel.bind("<Enter>", lambda event: show_tooltip(event, tooltip))
            titleLabel.bind("<Leave>", hide_tooltip)
        sliderLabel = ctk.CTkLabel(slider_row, text=options[set])
        sliderLabel.grid(row=0, column=2, sticky="w")
        from_ = 0
        to = len(options)-1
        def sliderUpdate(a,b,c):
            sliderLabel.configure(text = options[int(var.get())])
        var.trace_add("write", sliderUpdate)
        slider = ctk.CTkSlider(slider_row, from_=from_, to=to, variable=var, width=width, height=height, border_width=5, number_of_steps=len(options) - 1)
        slider.grid(row=0, column=1, padx=(2, 8), sticky="w")
        slider.set(set)
        return slider, sliderLabel, titleLabel


    def makelabelentry(parent, text, var, row=0, width=50, padx=8, singleline=False, tooltip="", labelpadx=8):
        label = makelabel(parent, text, row, 0, tooltip, padx=labelpadx)
        entry = ctk.CTkEntry(parent, width=width, textvariable=var)
        entry.grid(row=row, column=(0 if singleline else 1), padx=padx, pady=1, sticky="nw")
        return entry, label

    #file dialog types: 0=openfile,1=savefile,2=opendir
    def makefileentry(parent, text, searchtext, var, row=0, width=200, filetypes=[], onchoosefile=None, singlerow=False, singlecol=True, dialog_type=0, tooltiptxt="", multiple=False):
        label = makelabel(parent, text, row,0,tooltiptxt,columnspan=3)
        def getfilename(var, text):
            initialDir = os.path.dirname(var.get())
            initialDir = initialDir if os.path.isdir(initialDir) else None
            fnam = None
            if dialog_type==2:
                fnam = zentk_askdirectory(title=text, mustexist=True, initialdir=initialDir)
            elif dialog_type==1:
                fnam = zentk_asksaveasfilename(title=text, filetypes=filetypes, defaultextension=filetypes, initialdir=initialDir)
                if not fnam:
                    fnam = ""
                else:
                    fnam = str(fnam).strip()
                    fnam = f"{fnam}.jsondb" if ".jsondb" not in fnam.lower() else fnam
            else:
                if multiple:
                    fnam = zentk_askopenfilenames(title=text,filetypes=filetypes, initialdir=initialDir)
                    fnam = "|".join(fnam)
                else:
                    fnam = zentk_askopenfilename(title=text,filetypes=filetypes, initialdir=initialDir)
            if fnam:
                var.set(fnam)
                if onchoosefile:
                    onchoosefile(var.get())
        entry = ctk.CTkEntry(parent, width, textvariable=var)
        button = ctk.CTkButton(parent, 50, text="Browse", command= lambda a=var,b=searchtext:getfilename(a,b))
        if singlerow:
            if singlecol:
                entry.grid(row=row, column=0, padx=((94)+8), pady=2, stick="w")
                button.grid(row=row, column=0, padx=((94)+width+12), pady=2, stick="w")
            else:
                entry.grid(row=row, column=1, padx=8, pady=2, stick="w")
                button.grid(row=row, column=1, padx=(width+12), pady=2, stick="w")
        else:
            if singlecol:
                entry.grid(row=row+1, column=0, columnspan=3, padx=8, pady=2, stick="w")
                button.grid(row=row+1, column=0, columnspan=3, padx=(width+12), pady=2, stick="w")
            else:
                entry.grid(row=row+1, column=0, columnspan=1, padx=8, pady=2, stick="w")
                button.grid(row=row+1, column=1, columnspan=1, padx=8, pady=2, stick="w")
        return label, entry, button

    def model_searcher():
        searchbox1 = None
        searchbox2 = None
        modelsearch1_var = ctk.StringVar(value="")
        modelsearch2_var = ctk.StringVar(value="")
        fileinfotxt_var = ctk.StringVar(value="")
        # Create popup window
        popup = ctk.CTkToplevel(root)
        popup.title("Model File Browser")
        popup.geometry("400x400")
        searchedmodels = []
        searchedsizes = []

        def hfsearch_get_help():
            popup.destroy()
            display_help()

        def confirm_search_model_choice():
            nonlocal modelsearch1_var, modelsearch2_var, model_var, fileinfotxt_var
            if modelsearch1_var.get()!="" and modelsearch2_var.get()!="":
                model_var.set(f"https://huggingface.co/{modelsearch1_var.get()}/resolve/main/{modelsearch2_var.get()}")
            popup.destroy()
        def update_search_quant_file_size(a,b,c):
            nonlocal modelsearch1_var, modelsearch2_var, fileinfotxt_var, searchedmodels, searchedsizes, searchbox2
            try:
                selected_index = searchbox2.cget("values").index(modelsearch2_var.get())
                pickedsize = searchedsizes[selected_index]
                fileinfotxt_var.set(f"Size: {round(pickedsize/1024/1024/1024,2)} GiB" if pickedsize is not None else "Size: Unknown (missing file metadata or parts)")
            except Exception:
                fileinfotxt_var.set("")
        def fetch_search_quants(a,b,c):
            nonlocal modelsearch1_var, modelsearch2_var, fileinfotxt_var, searchedmodels, searchedsizes
            try:
                if modelsearch1_var.get()=="":
                    return
                searchedmodels = []
                searchedsizes = []
                # Model metadata includes all files, avoiding a truncated tree page.
                resp = make_url_request(f"https://huggingface.co/api/models/{modelsearch1_var.get()}/revision/main?blobs=true",None,'GET',{},10)
                files = {m["rfilename"]: m.get("size") for m in resp["siblings"]}
                for filename, size in files.items():
                    if not filename.lower().endswith(".gguf"):
                        continue
                    match = re.search(r'-(\d{5})-of-(\d{5})\.gguf$', filename, re.IGNORECASE)
                    if match:
                        if int(match.group(1)) != 1:
                            continue
                        # Sum actual sizes: the final shard is usually smaller.
                        sizes = [files.get(filename[:match.start(1)] + f"{part:05d}" + filename[match.end(1):])
                                 for part in range(1, int(match.group(2)) + 1)]
                        size = sum(sizes) if sizes and all(s is not None for s in sizes) else None
                    searchedmodels.append(filename)
                    searchedsizes.append(size)
                searchbox2.configure(values=searchedmodels)
                if len(searchedmodels)>0:
                    quants = ["q4k","q4_k","q4", "q3", "q5", "q6", "q8"] #autopick priority
                    chosen_model = searchedmodels[0]
                    found_good = False
                    for quant in quants:
                        for filename in searchedmodels:
                            if quant in filename.lower():
                                chosen_model = filename
                                found_good = True
                                break
                        if found_good:
                            break
                    modelsearch2_var.set(chosen_model)
                    update_search_quant_file_size(1,1,1)
                else:
                    modelsearch2_var.set("")
                    fileinfotxt_var.set("")
            except Exception as e:
                modelsearch1_var.set("")
                modelsearch2_var.set("")
                fileinfotxt_var.set("")
                print(f"Error: {e}")
        def fetch_search_models():
            from tkinter import messagebox
            nonlocal searchbox1, searchbox2, modelsearch1_var, modelsearch2_var, fileinfotxt_var
            try:
                modelsearch1_var.set("")
                modelsearch2_var.set("")
                fileinfotxt_var.set("")
                searchbox1.configure(values=[])
                searchbox2.configure(values=[])
                searchedmodels = []
                searchbase = model_search.get().strip()
                if searchbase=="":
                    return
                urlcode = urllib.parse.urlencode({"search":searchbase,"filter":"gguf","limit":100}, doseq=True)
                urlcode2 = urllib.parse.urlencode({"search":searchbase,"limit":100}, doseq=True)
                resp = make_url_request(f"https://huggingface.co/api/models?{urlcode}",None,'GET',{},10)
                for m in resp:
                    searchedmodels.append(m["id"])
                if len(resp)<=3: # Include repositories whose GGUF tag is missing.
                    resp2 = make_url_request(f"https://huggingface.co/api/models?{urlcode2}",None,'GET',{},10)
                    for m in resp2:
                        if m["id"] not in searchedmodels:
                            searchedmodels.append(m["id"])

                if len(searchedmodels)==0:
                    messagebox.showinfo("No Results Found", "Search found no results")
                searchbox1.configure(values=searchedmodels)
                if len(searchedmodels)>0:
                    modelsearch1_var.set(searchedmodels[0])
                else:
                    modelsearch1_var.set("")
            except Exception as e:
                modelsearch1_var.set("")
                modelsearch2_var.set("")
                fileinfotxt_var.set("")
                print(f"Error: {e}")

        ctk.CTkLabel(popup, text="Enter Search String:").pack(pady=(10, 0))
        model_search = ctk.CTkEntry(popup, width=300)
        model_search.pack(pady=5)
        model_search.insert(0, "")

        ctk.CTkButton(popup, text="Search Huggingface", command=fetch_search_models).pack(pady=5)

        ctk.CTkLabel(popup, text="Selected Model:").pack(pady=(10, 0))
        searchbox1 = ctk.CTkComboBox(popup, values=[], width=340, variable=modelsearch1_var, state="readonly")
        searchbox1.pack(pady=5)
        ctk.CTkLabel(popup, text="Selected Quant:").pack(pady=(10, 0))
        searchbox2 = ctk.CTkComboBox(popup, values=[], width=340, variable=modelsearch2_var, state="readonly")
        searchbox2.pack(pady=5)
        modelsearch1_var.trace_add("write", fetch_search_quants)
        modelsearch2_var.trace_add("write", update_search_quant_file_size)
        ctk.CTkLabel(popup, text="", textvariable=fileinfotxt_var, text_color="#ffff00").pack(pady=(10, 0))
        ctk.CTkButton(popup, text="Confirm Selection", command=confirm_search_model_choice).pack(pady=5)
        ctk.CTkButton(popup, text="Get Help", fg_color="#992222", hover_color="#bb3333", command=hfsearch_get_help).pack(pady=5)

        popup.transient(root)

    # decided to follow yellowrose's and kalomaze's suggestions, this function will automatically try to determine GPU identifiers
    # run in new thread so it doesnt block. does not return anything, instead overwrites specific values and redraws GUI
    def auto_set_backend_gui(manual_select=False):
        global exitcounter, runmode_untouched
        try:
            if manual_select:
                print("\nA .kcppt template was selected from GUI - automatically selecting your backend...")
                runmode_untouched = True
            fetch_gpu_properties(True,True)
            found_new_backend = False

            # check for avx2 and avx support
            is_oldpc_ver = "Use CPU" not in runopts #on oldcpu ver, default lib does not exist
            cpusupport = old_cpu_check() # 0 if has avx2, 1 if has avx, 2 if has nothing
            eligible_cuda = (cpusupport<1 and not is_oldpc_ver) or (cpusupport<2 and is_oldpc_ver)

            #autopick cublas if suitable, requires at least 3.5GB VRAM to auto pick
            #we do not want to autoselect hip/cublas if the user has already changed their desired backend!
            if eligible_cuda and exitcounter < 100 and MaxMemory[0]>3500000000 and runmode_untouched and (("Use CUDA" in runopts and CUDevicesNames[0]!="") or "Use hipBLAS (ROCm)" in runopts) and (any(CUDevicesNames)):
                if "Use CUDA" in runopts:
                    runopts_var.set("Use CUDA")
                    gpu_choice_var.set("0")
                    print(f"Auto Selected CUDA Backend (flag={cpusupport})\n")
                    found_new_backend = True
                elif "Use hipBLAS (ROCm)" in runopts:
                    runopts_var.set("Use hipBLAS (ROCm)")
                    gpu_choice_var.set("0")
                    print(f"Auto Selected HIP Backend (flag={cpusupport})\n")
                    found_new_backend = True
            elif exitcounter < 100 and (1 in VKIsDGPU) and runmode_untouched:
                for i in range(0,len(VKIsDGPU)):
                    if VKIsDGPU[i]==1:
                        if cpusupport<1 and "Use Vulkan" in runopts:
                            runopts_var.set("Use Vulkan")
                        elif cpusupport<2 and "Use Vulkan (Old CPU)" in runopts:
                            runopts_var.set("Use Vulkan (Old CPU)")
                        elif "Use Vulkan (Older CPU)" in runopts:
                            runopts_var.set("Use Vulkan (Older CPU)")
                        else:
                            break
                        gpu_choice_var.set(str(i))
                        print(f"Auto Selected Vulkan Backend (flag={cpusupport})\n")
                        found_new_backend = True
                        break
            if not found_new_backend and runmode_untouched:
                if runopts_var.get()=="Use CPU" and cpusupport==1 and "Use CPU (Old CPU)" in runopts:
                    runopts_var.set("Use CPU (Old CPU)")
                elif runopts_var.get()=="Use CPU" and cpusupport==2 and "Failsafe Mode (Older CPU)" in runopts:
                    runopts_var.set("Failsafe Mode (Older CPU)")
            if not found_new_backend:
                print(f"Auto Selected Default Backend (flag={cpusupport})\n")
            changed_gpu_choice_var()
        except Exception:
            pass

    def on_picked_model_file(filepath):
        if filepath and (filepath.lower().endswith('.kcpps') or filepath.lower().endswith('.kcppt')):
            #load it as a config file instead
            if filepath.lower().endswith('.kcpps'):
                global runmode_untouched
                runmode_untouched = False
            try:
                config = read_config_file(filepath)
            except (OSError, ValueError) as ex:
                show_gui_msgbox("Invalid Config", f"Could not load config '{filepath}': {ex}")
                return
            import_vars(config)

    def gui_changed_modelfile(*args):
        global importvars_in_progress
        if not importvars_in_progress:
            filepath = model_var.get()
            sdfilepath = sd_model_var.get()
            whisperfilepath = whisper_model_var.get()
            alignerfilepath = transcribe_aligner_var.get()
            mmprojfilepath = mmproj_var.get()
            draftmodelpath = draftmodel_var.get()
            ttsmodelpath = tts_model_var.get() if ttsgpu_var.get()==1 else ""
            embdmodelpath = embeddings_model_var.get() if embeddings_gpu_var.get()==1 else ""
            musicllmpath = musicllm_var.get()
            musicditpath = musicdiffusion_var.get()
            musicvaepath = musicvae_var.get()
            extract_modelfile_params(filepath,sdfilepath,whisperfilepath,alignerfilepath,mmprojfilepath,draftmodelpath,ttsmodelpath,embdmodelpath,musicllmpath,musicditpath,musicvaepath)
            changed_gpulayers_estimate()
        pass

    def changed_autofit(*args):
        global runmode_untouched
        orig_rmu = runmode_untouched
        update_runmode_gui()
        runmode_untouched = orig_rmu
        changed_gpulayers_estimate()

    def changed_gpulayers_estimate(*args):
        autoset_gpu_layers(int(contextsize_text[context_var.get()]),sd_quant_option(sd_quant_var.get()),int(batchsize_values[int(blas_size_var.get())]),musiclowvram_var.get()==1)
        max_gpu_layers = (f"{modelfile_extracted_meta[1][0]+1}" if (modelfile_extracted_meta and modelfile_extracted_meta[1] and modelfile_extracted_meta[1][0]!=0) else "")
        index = runopts_var.get()
        gpu_be = (index == "Use Vulkan" or index == "Use Vulkan (Old CPU)" or index == "Use Vulkan (Older CPU)" or index == "Use CUDA" or index == "Use hipBLAS (ROCm)")
        layercounter_label.grid(row=6, column=0, padx=230, sticky="W")
        quick_layercounter_label.grid(row=6, column=1, padx=75, sticky="W")
        if sys.platform=="darwin" and gpulayers_var.get()=="-1" and max_gpu_layers:
            quick_layercounter_label.configure(text=f"(Auto) ({max_gpu_layers} Total Layers)")
            layercounter_label.configure(text=f"(Auto) ({max_gpu_layers} Total Layers)")
        elif gpu_be and gpulayers_var.get()=="-1" and max_gpu_layers:
            quick_layercounter_label.configure(text=f"(Auto) ({max_gpu_layers} Total Layers)")
            layercounter_label.configure(text=f"(Auto) ({max_gpu_layers} Total Layers)")
        elif gpu_be and gpulayers_var.get()=="":
            quick_layercounter_label.configure(text="(Set -1 for Auto)")
            layercounter_label.configure(text="(Set -1 for Auto)")
        else:
            layercounter_label.grid_remove()
            quick_layercounter_label.grid_remove()

        if autofit_var.get()==1:
            layercounter_label.grid_remove()
            quick_layercounter_label.grid_remove()

    def changed_gpu_choice_var(*args):
        global exitcounter
        if exitcounter > 100:
            return
        if gpu_choice_var.get()!="All":
            try:
                s = int(gpu_choice_var.get())
                v = runopts_var.get()
                if v == "Use Vulkan" or v == "Use Vulkan (Old CPU)" or v == "Use Vulkan (Older CPU)":
                    quick_gpuname_label.configure(text=VKDevicesNames[s])
                    gpuname_label.configure(text=VKDevicesNames[s])
                else:
                    quick_gpuname_label.configure(text=CUDevicesNames[s])
                    gpuname_label.configure(text=CUDevicesNames[s])
            except Exception:
                pass
        else:
            quick_gpuname_label.configure(text="(dGPUs only, tensor split sets ratio)")
            gpuname_label.configure(text="(dGPUs only, tensor split sets ratio)")

    gpu_choice_var.trace_add("write", changed_gpu_choice_var)
    gpulayers_var.trace_add("write", changed_gpulayers_estimate)

    def toggleswa(a,b,c):
        if swa_var.get()==1:
            swa_padding_entry.grid()
            swa_padding_label.grid()
        else:
            swa_padding_entry.grid_remove()
            swa_padding_label.grid_remove()

    def togglesmartcache(a,b,c):
        if smartcache_var.get()==1:
            fastforward_var.set(1)
            cacheslots_entry.grid()
            cacheslots_label.grid()
        else:
            cacheslots_entry.grid_remove()
            cacheslots_label.grid_remove()

    def togglefastforward(a,b,c):
        if fastforward_var.get()==0:
            contextshift_var.set(0)
            smartcontext_var.set(0)
            smartcache_var.set(0)

    def togglectxshift(a,b,c):
        if contextshift_var.get()==0:
            smartcontextbox.grid()
        else:
            fastforward_var.set(1)
            smartcontextbox.grid_remove()
        qkvslider.grid()
        qkvlabel.grid()
        if flashattention_var.get()==0 and (quantkv_var.get()>1):
            noqkvlabel.grid()
        else:
            noqkvlabel.grid_remove()


    def toggleflashattn(a,b,c):
        qkvslider.grid()
        qkvlabel.grid()
        if flashattention_var.get()==0 and (quantkv_var.get()>1):
            noqkvlabel.grid()
        else:
            noqkvlabel.grid_remove()
        changed_gpulayers_estimate()

    def guibench():
        args.benchmark = "stdout"
        launchbrowser.set(0)
        guilaunch()

    def changerunmode(a,b,c):
        global runmode_untouched
        runmode_untouched = False
        update_runmode_gui()

    def update_runmode_gui():
        index = runopts_var.get()
        if index == "Use Vulkan" or index == "Use Vulkan (Old CPU)" or index == "Use Vulkan (Older CPU)" or index == "Use CUDA" or index == "Use hipBLAS (ROCm)":
            quick_gpuname_label.grid(row=3, column=1, padx=75, sticky="W")
            gpuname_label.grid(row=3, column=0, padx=230, sticky="W")
            gpu_selector_label.grid(row=3, column=0, padx = 8, pady=1, stick="nw")
            quick_gpu_selector_label.grid(row=3, column=0, padx = 8, pady=1, stick="nw")
            CUDA_gpu_selector_box.grid(row=3, column=0, padx=160, pady=1, stick="nw")
            CUDA_quick_gpu_selector_box.grid(row=3, column=1, padx=8, pady=1, stick="nw")
            maingpu_label.grid(row=8, column=0, padx = 270, pady=1, stick="nw")
            maingpu_entry.grid(row=8, column=0, padx = 340, pady=1, stick="nw")
            lowvram_box.grid(row=4, column=0, padx=8, pady=1, stick="nw")
            splitmode_box.grid(row=4, column=0, padx=230, pady=1, stick="nw")
            splitmode_box_label.grid(row=4, column=0, padx=160, pady=1, stick="nw")
        else:
            quick_gpuname_label.grid_remove()
            gpuname_label.grid_remove()
            gpu_selector_label.grid_remove()
            CUDA_gpu_selector_box.grid_remove()
            quick_gpu_selector_label.grid_remove()
            CUDA_quick_gpu_selector_box.grid_remove()
            maingpu_label.grid_remove()
            maingpu_entry.grid_remove()
            lowvram_box.grid_remove()
            splitmode_box.grid_remove()
            splitmode_box_label.grid_remove()

        if index == "Use CUDA" or index == "Use hipBLAS (ROCm)":
            mmq_box.grid(row=4, column=0, padx=340, pady=1,  stick="nw")
            quick_mmq_box.grid(row=4, column=1, padx=8, pady=1,  stick="nw")
        else:
            mmq_box.grid_remove()
            quick_mmq_box.grid_remove()

        if index == "Use Vulkan" or index == "Use Vulkan (Old CPU)" or index == "Use Vulkan (Older CPU)" or index == "Use CUDA" or index == "Use hipBLAS (ROCm)" or rpcmode_var.get()=="connect":
            gpu_layers_label.grid(row=6, column=0, padx=8, pady=1, stick="nw")
            gpu_layers_entry.grid(row=6, column=0, padx=160, pady=1, stick="nw")
            quick_gpu_layers_label.grid(row=6, column=0, padx = 8, pady=1, stick="nw")
            quick_gpu_layers_entry.grid(row=6, column=1, padx=8, pady=1, stick="nw")
            tensor_split_label.grid(row=8, column=0, padx = 8, pady=1, stick="nw")
            tensor_split_entry.grid(row=8, column=0, padx = 160, pady=1, stick="nw")
        elif sys.platform=="darwin":
            gpu_layers_label.grid(row=6, column=0, padx=8, pady=1, stick="nw")
            gpu_layers_entry.grid(row=6, column=0, padx=160, pady=1, stick="nw")
            quick_gpu_layers_label.grid(row=6, column=0, padx = 8, pady=1, stick="nw")
            quick_gpu_layers_entry.grid(row=6, column=1, padx=8, pady=1, stick="nw")
            tensor_split_label.grid_remove()
            tensor_split_entry.grid_remove()
        else:
            gpu_layers_label.grid_remove()
            gpu_layers_entry.grid_remove()
            quick_gpu_layers_label.grid_remove()
            quick_gpu_layers_entry.grid_remove()
            tensor_split_label.grid_remove()
            tensor_split_entry.grid_remove()

        if autofit_var.get()==1:
            gpu_layers_label.grid_remove()
            gpu_layers_entry.grid_remove()
            quick_gpu_layers_label.grid_remove()
            quick_gpu_layers_entry.grid_remove()
            autofit_padding_label.grid(row=6, column=0, padx=8, pady=1, stick="nw")
            autofit_padding_entry.grid(row=6, column=0, padx=160, pady=1, stick="nw")
            moecpu_box.grid_remove()
            ffncpu_box.grid_remove()
            tenos_box.grid_remove()
            moecpu_box_lbl.grid_remove()
            ffncpu_box_lbl.grid_remove()
            tenos_box_lbl.grid_remove()
        else:
            autofit_padding_label.grid_remove()
            autofit_padding_entry.grid_remove()
            moecpu_box.grid()
            ffncpu_box.grid()
            tenos_box.grid()
            moecpu_box_lbl.grid()
            ffncpu_box_lbl.grid()
            tenos_box_lbl.grid()

        changed_gpulayers_estimate()
        changed_gpu_choice_var()

    # presets selector
    makelabel(quick_tab, "Backend:", 1,0,"Select a backend to use.\nCUDA runs on Nvidia GPUs, and is much faster.\nVulkan works on all GPUs but is somewhat slower.\nOtherwise, runs on CPU only.\nNoAVX2 and Failsafe modes support older PCs.")

    runoptbox = ctk.CTkComboBox(quick_tab, values=runopts, width=190,variable=runopts_var, state="readonly")
    runoptbox.grid(row=1, column=1,padx=8, stick="nw")
    runoptbox.set(runopts[0]) # Set to first available option

    # gpu options
    quick_gpu_selector_label = makelabel(quick_tab, "GPU ID:", 3,0,"Which GPU ID to load the model with.\nNormally your main GPU is #1, but it can vary for multi GPU setups.",padx=8)
    CUDA_quick_gpu_selector_box = ctk.CTkComboBox(quick_tab, values=CUDevices, width=60, variable=gpu_choice_var, state="readonly")
    CUDA_quick_gpu_selector_box.grid(row=3, column=1, padx=8, pady=1, stick="nw")
    quick_gpuname_label = ctk.CTkLabel(quick_tab, text="")
    quick_gpuname_label.grid(row=3, column=1, padx=75, sticky="W")
    quick_gpuname_label.configure(text_color="#ffff00")
    quick_gpu_layers_entry,quick_gpu_layers_label = makelabelentry(quick_tab,"GPU Layers:", gpulayers_var, 6, 50,tooltip="How many layers to offload onto the GPU.\nUsage varies based on model type and increases with model and context size.\nRequires some trial and error to find the best fit value.\n\nNote: The auto estimation is often inaccurate! Please set layers yourself for best results!")
    quick_gpu_layers_label.grid(row=6, column=0, padx = 8, pady=1, stick="nw")
    quick_gpu_layers_entry.grid(row=6, column=1, padx=8, pady=1, stick="nw")
    quick_layercounter_label = ctk.CTkLabel(quick_tab, text="")
    quick_layercounter_label.grid(row=6, column=1, padx=75, sticky="W")
    quick_layercounter_label.configure(text_color="#ffff00")
    quick_mmq_box = makecheckbox(quick_tab,  "Use MMQ", mmq_var, 4,1,tooltiptxt="Enable MMQ mode instead of CuBLAS for prompt processing. Read the wiki. Speed may vary.")

    # quick boxes
    quick_boxes = {
        "Launch Browser": [launchbrowser, "Launches your default browser after model loading is complete"],
        "Use MMAP": [usemmap,  "Use mmap to load models if enabled, model will not be unloadable"],
        "Use ContextShift": [contextshift_var, "Uses Context Shifting to reduce reprocessing.\nRecommended. Check the wiki for more info."],
        "Remote Tunnel": [remotetunnel_var,  "Creates a trycloudflare tunnel.\nAllows you to access koboldcpp from other devices over an internet URL."],
        "Use FlashAttention": [flashattention_var, "Enable flash attention for GGUF models."],
        "Force AutoFit": [autofit_var, "Automatically attempt to fit the model in the best possible way. Overrides everything else.\nNot recommended for multi model setups. Experimental."],
        "Quiet Mode": [quietmode, "Prevents all generation related terminal output from being displayed."],
        "Use Jinja": [jinja_var, "Enables using jinja chat template formatting for chat completions endpoint. Other endpoints are unaffected."]
    }

    for idx, (name, properties) in enumerate(quick_boxes.items()):
        makecheckbox(quick_tab, name, properties[0], int(idx/2) + 20, idx % 2, tooltiptxt=properties[1])

    # context size
    quick_context_slider, _, _ = makeslider(quick_tab, "Context Size:", contextsize_text, context_var, 40, width=280, set=default_contextsize_index, tooltip="What is the maximum context size to support. Model specific. You cannot exceed it.\nLarger contexts require more memory, and not all models support it.")

    # load model
    makefileentry(quick_tab, "GGUF Text Model:", "Select GGUF or GGML Model File", model_var, 50, 280, onchoosefile=on_picked_model_file,tooltiptxt="Select a GGUF or GGML model file on disk to be loaded.")
    model_var.trace_add("write", gui_changed_modelfile)
    ctk.CTkButton(quick_tab, width=70, text = "HF Search", command = model_searcher ).grid(row=51,column=1, stick="sw", padx=184, pady=2)

    # Hardware Tab
    # Keep the tab heading and the global action buttons fixed while allowing
    # the hardware options to scroll vertically on smaller windows.
    hardware_tab_container = tabcontent["Hardware"]
    hardware_tab_container.grid_columnconfigure(0, weight=1)
    hardware_tab_container.grid_rowconfigure(1, weight=1)
    hardware_tab = ctk.CTkScrollableFrame(
        hardware_tab_container,
        width=max(200, int(hardware_tab_container.cget("width")) - 8),
        height=max(200, int(hardware_tab_container.cget("height")) - 36),
        fg_color="transparent",
        corner_radius=0,
    )
    hardware_tab.grid(row=1, column=0, sticky="nsew", padx=2, pady=(0, 2))

    # presets selector
    makelabel(hardware_tab, "Backend:", 1,0,"Select a backend to use.\nCUDA runs on Nvidia GPUs, and is much faster.\nVulkan works on all GPUs but is somewhat slower.\nOtherwise, runs on CPU only.\nNoAVX2 and Failsafe modes support older PCs.")
    runoptbox = ctk.CTkComboBox(hardware_tab, values=runopts,  width=180,variable=runopts_var, state="readonly")
    runoptbox.grid(row=1, column=0,padx=160, stick="nw")
    runoptbox.set(runopts[0]) # Set to first available option

    # gpu options
    gpu_selector_label = makelabel(hardware_tab, "GPU ID:", 3,0,"Which GPU ID to load the model with.\nNormally your main GPU is #1, but it can vary for multi GPU setups.")
    CUDA_gpu_selector_box = ctk.CTkComboBox(hardware_tab, values=CUDevices, width=60, variable=gpu_choice_var, state="readonly")
    CUDA_gpu_selector_box.grid(row=3, column=0, padx=160, pady=1, stick="nw")
    gpuname_label = ctk.CTkLabel(hardware_tab, text="")
    gpuname_label.grid(row=3, column=0, padx=230, sticky="W")
    gpuname_label.configure(text_color="#ffff00")
    lowvram_box = makecheckbox(hardware_tab,  "No KV offload", lowvram_var, 4,0, tooltiptxt='Avoid offloading KV Cache or scratch buffers to VRAM.\nAllows more layers to fit, but may result in a large speed loss.')
    mmq_box = makecheckbox(hardware_tab,  "Use MMQ", mmq_var, 4,0,padx=340, tooltiptxt="Enable MMQ mode to use finetuned kernels instead of default CuBLAS/HipBLAS for prompt processing.\nRead the wiki. Speed may vary.")
    splitmode_box,splitmode_box_label = makelabelcombobox(hardware_tab, "SplitMode: ", splitmode_var, 4, width=(80), padx=(230), labelpadx=160, tooltiptxt="How to split the model across multiple GPUs. Layer split is default.", values=splitmode_choices)
    gpu_layers_entry,gpu_layers_label = makelabelentry(hardware_tab,"GPU Layers:", gpulayers_var, 6, 50, padx=160,singleline=True,tooltip="How many layers to offload onto the GPU.\nUsage varies based on model type and increases with model and context size.\nRequires some trial and error to find the best fit value.\n\nNote: The auto estimation is often inaccurate! Please set layers yourself for best results!")
    autofit_padding_entry,autofit_padding_label = makelabelentry(hardware_tab,"Autofit Padding (MB):", autofit_padding_var, 6, 50, padx=160,singleline=True,tooltip="How much spare allowance in MB should autofit reserve? If it's too little, the load might fail.")
    layercounter_label = ctk.CTkLabel(hardware_tab, text="")
    layercounter_label.grid(row=6, column=0, padx=230, sticky="W")
    layercounter_label.configure(text_color="#ffff00")
    tensor_split_entry,tensor_split_label = makelabelentry(hardware_tab, "Tensor Split:", tensor_split_str_vars, 8, 80, padx=160, singleline=True, tooltip='When using multiple GPUs this option controls how large tensors should be split across all GPUs.\nUses a comma-separated list of non-negative values that assigns the proportion of data that each GPU should get in order.\nFor example, "3,2" will assign 60% of the data to GPU 0 and 40% to GPU 1.')
    maingpu_entry,maingpu_label = makelabelentry(hardware_tab, "Main GPU:" , maingpu_var, 8, 50,padx=340,singleline=True,tooltip="Only for multi-gpu, which GPU ID to set as main?\nIf left blank or -1, uses default value.",labelpadx=270)

    # threads
    makelabelentry(hardware_tab, "Threads:" , threads_var, 11, 50, padx=160, singleline=True,tooltip="How many threads to use.\nRecommended value is your CPU core count, defaults are usually OK.")
    # blas thread specifier
    makelabelentry(hardware_tab, "Batch Threads:" , blas_threads_var, 11, 50,padx=340, singleline=True,tooltip="How many threads to use during batched processing.\nIf left blank, uses same value as regular thread count.",labelpadx=240)
    makelabelentry(hardware_tab, "Device Override", deviceoverride_var, 15, 120, padx=(160), singleline=True, tooltip="Set llama.cpp compatible device selection override. Comma separated (e.g. Vulkan0,Vulkan1). Overrides normal device choices.")

    # hardware checkboxes
    hardware_boxes = {
        "Launch Browser": [launchbrowser, "Launches your default browser after model loading is complete"],
        "High Priority": [highpriority, "Increases the koboldcpp process priority.\nMay cause lag or slowdown instead. Not recommended."],
        "Use MMAP": [usemmap, "Use mmap to load models if enabled, model will not be unloadable"],
        "Use mlock": [usemlock, "Enables mlock, preventing the RAM used to load the model from being paged out."],
        "Debug Mode": [debugmode, "Enables debug mode, with extra info printed to the terminal."],
        "Direct I/O": [usedirectio, "Use direct I/O when loading GGUF models. May improve cold-load times on some storage."],
        "Keep Foreground": [keepforeground, "Bring KoboldCpp to the foreground every time there is a new generation."],
        "CLI Terminal Only": [terminalonly, "Does not launch KoboldCpp HTTP server. Instead, enables KoboldCpp from the command line, accepting interactive console input and displaying responses to the terminal."],
        "No Op offload": [no_op_offload_var, "Disable offloading host tensor operations to the GPU for GGUF models.\nModel layer and KV cache offloading are controlled separately."],
    }

    for idx, (name, properties) in enumerate(hardware_boxes.items()):
        makecheckbox(hardware_tab, name, properties[0], int(idx/2) + 30, 0, padx=(160 if idx % 2 else 8), tooltiptxt=properties[1])

    # blas batch size
    makeslider(hardware_tab, "Batch Size:", batchsize_text, blas_size_var, 16,width=200, set=6,tooltip="How many tokens to process at once per batch.\nLarger values use more memory.")
    blas_size_var.trace_add("write", changed_gpulayers_estimate)
    ubatch_slider, _, _ = makeslider(hardware_tab, "Physical Batch Size:", ubatchsize_text, ubatch_size_var, 17,width=200, set=0,tooltip="How many tokens to process at once in each physical batch.\nThe default matches Batch Size. Smaller values may use less memory.")

    def update_ubatch_limit(*unused):
        batch_index = blas_size_var.get()
        # A batch size of -1 disables batching, so only the default is applicable.
        ubatch_slider.configure(to=max(1, batch_index), number_of_steps=max(1, batch_index), state="normal" if batch_index else "disabled")
        ubatch_slider.set(min(ubatch_size_var.get(), batch_index))

    def clamp_ubatch_size(*unused):
        if ubatch_size_var.get() > blas_size_var.get():
            ubatch_slider.set(blas_size_var.get())

    blas_size_var.trace_add("write", update_ubatch_limit)
    ubatch_size_var.trace_add("write", clamp_ubatch_size)
    update_ubatch_limit()

    # Vulkan Flash Attention tuning. These controls are ignored by non-Vulkan backends.
    makelabel(hardware_tab, "Vulkan Flash Attention (advanced):", 19, 0,
              "These settings affect the Vulkan backend only. Defaults match the tested prefill-only split submission configuration.")
    makecheckbox(hardware_tab, "Use separate submit/wait per FA split", vk_fa_submit_each_split_var, 20, 0,
                 tooltiptxt="For large prefill batches, submit each KV partition as its own Vulkan job and wait for completion. This reduces long-running dispatches on drivers with coarse preemption. Token-by-token decoding continues to use the combined dispatch because of the minimum query-row threshold.")
    makelabelentry(hardware_tab, "Max KV positions per split (0=disable cap):", vk_fa_max_kv_per_split_var, 21, 70, padx=280, singleline=True,
                   tooltip="Upper target for the KV sequence length assigned to one Flash Attention split. 4096 is the tested value. Set to 0 to disable the additional KV split cap; separate submissions will then not be selected.")
    makelabelentry(hardware_tab, "Minimum query rows for separate submits:", vk_fa_min_query_rows_var, 22, 70, padx=280, singleline=True,
                   tooltip="Separate submissions are used only when the query batch has at least this many rows. The tested default is 64, keeping one-token decode on the normal combined split-K dispatch. Must be at least 1.")
    makecheckbox(hardware_tab, "Flash Attention diagnostics", vk_fa_diagnostics_var, 23, 0,
                 tooltiptxt="Enables detailed Flash Attention operation, split planning, dispatch, and per-partition submit/wait logs. Disabled by default to avoid verbose logs.")

    makecheckbox(hardware_tab, "Use FlashAttention", flashattention_var, 100, command=toggleflashattn,  tooltiptxt="Enable flash attention for GGUF models.")

    makecheckbox(hardware_tab, "Force AutoFit", autofit_var, 100,0,command=changed_autofit,padx=160, tooltiptxt="Automatically attempt to fit the model in the best possible way. Overrides everything else.\nNot recommended for multi model setups. Experimental.")
    ctk.CTkButton(hardware_tab , text = "Run Benchmark", command = guibench ).grid(row=110,column=0, stick="nw", padx= 8, pady=2)


    # Context Tab
    context_tab = tabcontent["Context"]
    # Context checkboxes
    smartcontextbox = makecheckbox(context_tab, "Use SmartContext", smartcontext_var, 3, padx=330,tooltiptxt="Uses SmartContext. Now considered outdated and not recommended.\nCheck the wiki for more info.")
    makecheckbox(context_tab, "Use ContextShift", contextshift_var, 3,padx=180,tooltiptxt="Uses Context Shifting to reduce reprocessing.\nRecommended. Check the wiki for more info.", command=togglectxshift)
    makecheckbox(context_tab, "Use FastForwarding", fastforward_var, 3,tooltiptxt="Use fast forwarding to recycle previous context (always reprocess if disabled).\nRecommended.", command=togglefastforward)
    makecheckbox(context_tab, "Allow SWA", swa_var, 4,tooltiptxt="SWA will be enabled automatically on models that support it. SWA saves memory but cannot be used with context shifting.", command=toggleswa)
    swa_padding_entry,swa_padding_label = makelabelentry(context_tab,"SWA Padding Tokens:", swa_padding_var, 4, 50, padx=300,singleline=True,tooltip="If the SWA is too small, you can expand it with padding, allowing for greater distance context rewinds.",labelpadx=160)
    makecheckbox(context_tab, "Use SmartCache", smartcache_var, 5,tooltiptxt="Enables intelligent context switching by saving KV cache snapshots to RAM. Requires fast forwarding.", command=togglesmartcache)
    cacheslots_entry, cacheslots_label = makelabelentry(context_tab, "CacheSlots:", smartcacheslots_var, row=5, padx=(300), singleline=True, tooltip="Number of slots for smartcache",labelpadx=(220))

    # context size
    context_slider, _, _ = makeslider(context_tab, "Context Size:",contextsize_text, context_var, 18, width=280, set=default_contextsize_index,tooltip="What is the maximum context size to support. Model specific. You cannot exceed it.\nLarger contexts require more memory, and not all models support it.")
    context_var.trace_add("write", changed_gpulayers_estimate)
    makelabelentry(context_tab, "Default Gen Amt:", defaultgenamt_var, row=20, padx=(120), singleline=True, tooltip="How many tokens to generate by default, if not specified. Must be smaller than context size. Usually, your frontend GUI will override this.")
    makelabelentry(context_tab, "Prompt Limit:", genlimit_var, row=20, padx=(300), singleline=True, tooltip="If set, restricts max output tokens to this limit regardless of API request. Set to 0 to disable.",labelpadx=(210))
    makelabelentry(context_tab, "Default Params:", gen_defaults_var, row=21, width=200, padx=(110), singleline=True, tooltip='Set default generation parameters for incoming API payloads.\nSpecified as JSON fields: {"KEY1":"VALUE1", "KEY2":"VALUE2"...}')
    makecheckbox(context_tab, "Override", gen_defaults_overwrite_var, row=21,padx=(330), tooltiptxt="Allow the gendefaults parameters to overwrite the original value in API payloads.")

    nativectx_entry, nativectx_label = makelabelentry(context_tab, "Override Native Context:", customrope_nativectx, row=23, padx=(146), singleline=True, tooltip="Overrides the native trained context of the loaded model with a custom value to be used for Rope scaling.")
    customrope_scale_entry, customrope_scale_label = makelabelentry(context_tab, "RoPE Scale:", customrope_scale, row=23, padx=(100), singleline=True, tooltip="For Linear RoPE scaling. RoPE frequency scale.")
    customrope_base_entry, customrope_base_label = makelabelentry(context_tab, "Base:", customrope_base, row=23, padx=(220), singleline=True, tooltip="For NTK Aware Scaling. RoPE frequency base.",labelpadx=(180))
    def togglerope(a,b,c):
        manualropebox.grid_remove()
        nativectx_label.grid_remove()
        nativectx_entry.grid_remove()
        customrope_scale_label.grid_remove()
        customrope_scale_entry.grid_remove()
        customrope_base_label.grid_remove()
        customrope_base_entry.grid_remove()
        if customrope_var.get() == 1:
            manualropebox.grid(row=22, column=0,padx=(200), pady=1, stick="nw")
            if manualrope_var.get() == 1:
                customrope_scale_label.grid(row=23, column=0, padx=8, pady=1, stick="nw")
                customrope_scale_entry.grid(row=23, column=0, padx=(100), pady=1, stick="nw")
                customrope_base_label.grid(row=23, column=0, padx=(180), pady=1, stick="nw")
                customrope_base_entry.grid(row=23, column=0,  padx=(220), pady=1, stick="nw")
            else:
                nativectx_label.grid(row=23, column=0, padx=8, pady=1, stick="nw")
                nativectx_entry.grid(row=23, column=0, padx=(146), pady=1, stick="nw")

    manualropebox = makecheckbox(context_tab, "Manual Rope Scale", variable=manualrope_var, row=22, command=togglerope, padx=(200), tooltiptxt="Set RoPE base and scale manually.")

    makecheckbox(context_tab, "Custom RoPE Config", variable=customrope_var, row=22, command=togglerope,tooltiptxt="Override the default RoPE configuration with custom RoPE scaling.")
    noqkvlabel = makelabel(context_tab,"(Note: QuantKV works best with flash attention)",31,0,"Only K cache can be quantized, and performance can suffer.\nIn some cases, it might even use more VRAM when doing a full offload.")
    noqkvlabel.configure(text_color="#ff5555")
    qkvslider,qkvlabel,qkvtitle = makeslider(context_tab, "Quantize KV Cache:", quantkv_text, quantkv_var, 30, set=0,tooltip="Enable quantization of KV cache.\nRequires Flash Attention for full effect, otherwise only K cache is quantized.")
    quantkv_var.trace_add("write", toggleflashattn)
    makecheckbox(context_tab, "No BOS Token", nobostoken_var, 43, tooltiptxt="Prevents BOS token from being added at the start of any prompt. Usually NOT recommended for most models.")
    makecheckbox(context_tab, "Enable Guidance", enableguidance_var, 43,padx=(140), tooltiptxt="Enables the use of Classifier-Free-Guidance, which allows the use of negative prompts. Has performance and memory impact.")
    def togglejinja(a,b,c):
        if jinja_var.get()==1:
            jinjakwargsbox.grid()
            jinjakwargsboxlbl.grid()
            jinjathinkbox.grid()
            jinjathinklbl.grid()
        else:
            jinjakwargsbox.grid_remove()
            jinjakwargsboxlbl.grid_remove()
            jinjathinkbox.grid_remove()
            jinjathinklbl.grid_remove()
        changed_gpulayers_estimate()
    def togglejinjathink(a,b,c):
        curr = parse_json_object(jinja_kwargs_var.get(),"tempjinja")
        curr = (curr if curr else {})
        changed = False
        if jinja_think_var.get()=="true":
            curr["enable_thinking"] = True
            changed = True
        elif jinja_think_var.get()=="false":
            curr["enable_thinking"] = False
            changed = True
        elif "enable_thinking" in curr:
            del curr["enable_thinking"]
            changed = True
        if changed:
            jinja_kwargs_var.set(json.dumps(curr) if curr else "")
    def updatejinjathinktoggle(a,b,c):
        curr = parse_json_object(jinja_kwargs_var.get(),"tempjinja",True)
        curr = (curr if curr else {})
        if "enable_thinking" in curr:
            if curr["enable_thinking"] is True:
                jinja_think_var.set("true")
            elif curr["enable_thinking"] is False:
                jinja_think_var.set("false")
    def togglethinkeffort(a,b,c):
        curr = parse_json_object(gen_defaults_var.get(),"tempthink")
        curr = (curr if curr else {})
        changed = False
        if think_effort_var.get()!="default":
            curr["reasoning_effort"] = think_effort_var.get()
            changed = True
        elif "reasoning_effort" in curr:
            del curr["reasoning_effort"]
            changed = True
        if changed:
            gen_defaults_var.set(json.dumps(curr) if curr else "")
    def updategendefaults(a,b,c):
        curr = parse_json_object(gen_defaults_var.get(),"tempthink",True)
        curr = (curr if curr else {})
        if "reasoning_effort" in curr and curr["reasoning_effort"]:
            think_effort_var.set(curr["reasoning_effort"])
    makecheckbox(context_tab, "Use Jinja", jinja_var, row=45, command=togglejinja, tooltiptxt="Enables Jinja chat template formatting, including tool calls. Falls back to universal formatting if Jinja fails.")
    jinja_think_choices = ['default', 'true', 'false']
    jinjathinkbox, jinjathinklbl = makelabelcombobox(context_tab, "Jinja Thinking:", jinja_think_var, 45, command=togglejinjathink,labelpadx=(210), padx=300, width=100, tooltiptxt="Tries to enable or disable thinking in Jinja mode. This is a shortcut to setting Jinja Kwargs directly.", values=jinja_think_choices)
    jinjakwargsbox,jinjakwargsboxlbl = makelabelentry(context_tab, "Jinja Kwargs:", jinja_kwargs_var, row=47, width=160, labelpadx=(210), padx=(300), singleline=True, tooltip='Set additiona fields for Jinja JSON template parser, must be a valid json object.\nSpecified as JSON fields: {"KEY1":"VALUE1", "KEY2":"VALUE2"...}')
    think_effort_choices = ['default', 'xhigh', 'high', 'medium', 'low', 'minimal', 'none']
    makelabelcombobox(context_tab, "Think Effort:", think_effort_var, 47, command=togglethinkeffort, padx=84, width=100, tooltiptxt="Set the default thinking effort, can be overridden by the API.", values=think_effort_choices)
    jinja_var.trace_add("write", togglejinja)
    jinja_kwargs_var.trace_add("write", updatejinjathinktoggle)
    gen_defaults_var.trace_add("write", updategendefaults)
    makelabelentry(context_tab, "MoE Experts:", moeexperts_var, row=55, padx=(86), singleline=True, tooltip="Override number of MoE experts.")
    moecpu_box,moecpu_box_lbl = makelabelentry(context_tab, "MoE CPU Layers:", moecpu_var, row=55, padx=(254), singleline=True, tooltip="Force Mixture of Experts (MoE) weights of the first N layers to the CPU.\nSetting it higher than GPU layers has no effect.", labelpadx=(150))
    ffncpu_box,ffncpu_box_lbl = makelabelentry(context_tab, "FFN CPU Layers:", ffncpu_var, row=55, padx=(414), singleline=True, tooltip="Force dense FFN weights of the first N layers to the CPU.\nSetting it higher than GPU layers has no effect.", labelpadx=(314))
    makelabelentry(context_tab, "Override KV:", override_kv_var, row=57, padx=(86), singleline=True, width=130, tooltip="Override metadata value by key. Separate multiple values with commas. Format is name=type:value. Types: int, float, bool, str")
    tenos_box,tenos_box_lbl = makelabelentry(context_tab, "Override Tensors:", override_tensors_var, row=57, padx=(334), singleline=True, width=130, tooltip="Override selected backend for specific tensors matching tensor_name_regex_pattern=buffer_type, same as in llama.cpp.", labelpadx=(230))

    makelabelcombobox(context_tab, "Lazy Tensors:", lazy_mode_var, row=59, padx=100, width=90, values=["auto", "on", "off"], tooltiptxt="Load architecture-marked tensors such as Qwen PLE/ngram embeddings on demand. Auto: lazy for tensors larger than 4 GiB. On: always lazy. Off: keep resident, using more memory.")
    makelabelentry(context_tab, "MoE Cache MiB:", moe_cache_mib_var, row=59, labelpadx=220, padx=334, width=90, singleline=True, tooltip="Experimental GPU cache for CPU-resident MoE experts. 0 disables it. Uses additional VRAM; combine with MoE CPU Layers or Autofit. Avoid Low VRAM mode. CLI: --moe-cache-mib.")

    # Model Tab
    model_tab = tabcontent["Loaded Files"]

    makefileentry(model_tab, "Text Model:", "Select GGUF or GGML Model File", model_var, 1,width=205,singlerow=True, onchoosefile=on_picked_model_file,tooltiptxt="Select a GGUF or GGML model file on disk to be loaded.")
    ctk.CTkButton(model_tab, width=70, text = "HF Search", command = model_searcher ).grid(row=1,column=0, stick="nw", padx=(370), pady=2)
    makefileentry(model_tab, "Text Lora:", "Select Lora File",lora_var, 3,width=160,singlerow=True,tooltiptxt="Select an optional GGML Text LoRA adapter to use.\nLeave blank to skip.")
    makelabelentry(model_tab, "Multiplier: ", loramult_var, 3, 50,padx=(390),singleline=True,tooltip="Scale multiplier for Text LoRA Strength. Default is 1.0", labelpadx=(330))
    makefileentry(model_tab, "Mmproj File:", "Select Audio or Vision mmproj File", mmproj_var, 7,width=280,singlerow=True,tooltiptxt="Select a mmproj file to use for multimodal models for vision and audio recognition.\nLeave blank to skip.")
    makelabelentry(model_tab, "Vision MaxRes:", visionmaxres_var, 9, width=40, padx=(100), singleline=True, tooltip=f"Clamp MMProj vision maximum allowed resolution. Allowed values are between 512 to 2048 px (default {default_visionmaxres}).")
    makelabelentry(model_tab, "V.Min/Max Tok:", vision_min_tokens_var, 9, width=36, padx=(244), singleline=True, tooltip="Override the minimum tokens for the MMProj embedding (default -1).", labelpadx=(150))
    makelabelentry(model_tab, "", vision_max_tokens_var, 9, padx=(284),width=36, singleline=True, tooltip="Override the maximum tokens for the MMProj embedding (default -1).", labelpadx=(260))
    makecheckbox(model_tab, "V.Force CPU", mmprojcpu_var, 9, padx=340, tooltiptxt="Force CLIP for Vision mmproj always on CPU.")
    makefileentry(model_tab, "Draft Model:", "Select Speculative Text Model File", draftmodel_var, 11,width=280,singlerow=True,tooltiptxt="Select a draft text model file to use for speculative decoding.\nLeave blank to skip.")
    makelabelentry(model_tab, "Draft Amount: ", draftamount_var, 13, 40,padx=(100),singleline=True,tooltip="How many tokens to draft per chunk before verifying results")
    makelabelentry(model_tab, "Splits: ", draftgpusplit_str_vars, 13, 50,padx=(190),singleline=True,tooltip="Distribution of draft model layers. Leave blank to follow main model's gpu split. Only works if multi-gpu (All) selected in main model.", labelpadx=(150))
    makelabelentry(model_tab, "Layers: ", draftgpulayers_var, 13, 40,padx=(300),singleline=True,tooltip="How many layers to GPU offload for the draft model", labelpadx=(254))
    makecheckbox(model_tab, "Use MTP", usemtp_var, 13, 0,padx=(364),tooltiptxt="Allows using MTP layers for drafting in MTP models.")
    makefileentry(model_tab, "Embeds Model:", "Select Embeddings Model File", embeddings_model_var, 15, width=130,singlerow=True, filetypes=[("*.gguf","*.gguf")], tooltiptxt="Select an embeddings GGUF model that can be used to generate embedding vectors.")
    makelabelentry(model_tab, "ECtx: ", embeddings_ctx_var, 15, 50,padx=(335),singleline=True,tooltip="If set above 0, limits max context for embedding model to save memory.", labelpadx=(302))
    makecheckbox(model_tab, "GPU", embeddings_gpu_var, 15, 0,padx=(390),tooltiptxt="Uses the GPU for Embeddings.")
    embeddings_gpu_var.trace_add("write", gui_changed_modelfile)
    makefileentry(model_tab, "Preload Story:", "Select Preloaded Story File", preloadstory_var, 17,width=280,singlerow=True,tooltiptxt="Select an optional KoboldAI JSON savefile \nto be served on launch to any client.")
    savedatafile_tooltip = "Allows connected users to save and load data on this server. File is created automatically on launch if it does not exist. Clear the filename to disable."
    savedatafile_label, savedatafile_entry, savedatafile_button = makefileentry(model_tab, "SaveData File:", "Select or Create New SaveData Database File", savedatafile_var, 19,width=280,filetypes=[("KoboldCpp SaveDB", "*.jsondb")],singlerow=True,dialog_type=1,tooltiptxt=savedatafile_tooltip)
    savedatafile_enabled_var = ctk.IntVar(value=0)
    savedatafile_checkbox = makecheckbox(model_tab, "Enable Server Side SaveData File", savedatafile_enabled_var, row=19, tooltiptxt=savedatafile_tooltip)
    savedatafile_checkbox.configure(command=lambda: savedatafile_var.set("savedatafile.jsondb"))
    savedatafile_editing = False

    def update_savedatafile_row(*unused):
        show_file = bool(savedatafile_var.get()) or savedatafile_editing
        for widget in (savedatafile_label, savedatafile_entry, savedatafile_button):
            if show_file:
                widget.grid()
            else:
                widget.grid_remove()
        if show_file:
            savedatafile_checkbox.grid_remove()
        else:
            savedatafile_enabled_var.set(0)
            savedatafile_checkbox.grid()

    def savedatafile_focus_changed(editing):
        nonlocal savedatafile_editing
        savedatafile_editing = editing
        update_savedatafile_row()

    savedatafile_entry.bind("<FocusIn>", lambda event: savedatafile_focus_changed(True))
    savedatafile_entry.bind("<FocusOut>", lambda event: savedatafile_focus_changed(False))
    savedatafile_var.trace_add("write", update_savedatafile_row)
    update_savedatafile_row()
    makefileentry(model_tab, "MCP JSON:", "Select a mcp.json configuration file", mcpfile_var, 21,width=280,filetypes=[("MCP JSON", "*.json")],singlerow=True,tooltiptxt="Specify path to mcp.json which contains the Claude Desktop compatible MCP server config.")
    makefileentry(model_tab, "Chat Adapter:", "Select ChatCompletions Adapter File", chatcompletionsadapter_var, 24, width=184, filetypes=[("JSON Adapter", "*.json")], singlerow=True, tooltiptxt="Select an optional ChatCompletions Adapter JSON file to force custom instruct tags.")
    def pickpremadetemplate():
        initialDir = os.path.join(getdirpath(), 'kcpp_adapters')
        initialDir = initialDir if os.path.isdir(initialDir) else None
        fnam = zentk_askopenfilename(title="Pick Premade ChatCompletions Adapter",filetypes=[("JSON Adapter", "*.json")], initialdir=initialDir)
        if fnam:
            chatcompletionsadapter_var.set(fnam)
    ctk.CTkButton(model_tab, 64, text="Pick Premade", command=pickpremadetemplate).grid(row=24, column=0, padx=(350), pady=2, stick="nw")
    makefileentry(model_tab, "Jinja Template:", "Select a custom Jinja chat template", jinjatemplate_var, 30, width=280, filetypes=[("Jinja Template", "*.jinja")], singlerow=True, tooltiptxt="Select a custom Jinja chat template, will overwrite model jinja chat template")

    mmproj_var.trace_add("write", gui_changed_modelfile)
    draftmodel_var.trace_add("write", gui_changed_modelfile)
    makefileentry(model_tab, "Download Dir:", "Select directory to store all model downloads", download_dir_var, 35, width=280, singlerow=True, dialog_type=2, tooltiptxt="Specify a directory to store any downloaded models.")
    makecheckbox(model_tab, "Allow Launch Without Models", nomodel, 40, tooltiptxt="Allows running the WebUI with no model loaded.")

    # Network Tab
    network_tab = tabcontent["Network"]

    # interfaces
    makelabelentry(network_tab, "Host: ", host_var, row=1, width=150, padx=(50), singleline=True,tooltip="Select a specific host interface to bind to.\n(Defaults to all)")
    makelabelentry(network_tab, "Port: ", port_var, row=1, width=100, padx=(254), singleline=True,tooltip=f"Select the port to host the KoboldCPP webserver.\n(Defaults to {defaultport})",labelpadx=220)

    makecheckbox(network_tab, "Remote Tunnel", remotetunnel_var, 11,tooltiptxt="Creates a trycloudflare tunnel.\nAllows you to access koboldcpp from other devices over an internet URL.")
    makecheckbox(network_tab, "Quiet Mode", quietmode, 12,tooltiptxt="Prevents all generation related terminal output from being displayed.")
    makecheckbox(network_tab, "NoCertify Mode (Insecure)", nocertifymode, 12,padx=(200),tooltiptxt="Allows insecure SSL connections. Use this if you have cert errors and need to bypass certificate restrictions.")
    makecheckbox(network_tab, "Shared Multiplayer", multiplayer_var, 13,tooltiptxt="Hosts a shared multiplayer session that others can join.")
    makecheckbox(network_tab, "Enable WebSearch", websearch_var, 13,padx=(200),tooltiptxt="Enable the local search engine proxy so Web Searches can be done.")

    makefileentry(network_tab, "SSL Cert:", "Select Unencrypted SSL cert.pem file",ssl_cert_var, 20, width=200,filetypes=[("*.pem *.crt *.key", "*.pem *.crt *.cer *.key")], singlerow=True,tooltiptxt="Select your unencrypted .pem SSL certificate file for https.\nCan be generated with OpenSSL.")
    makefileentry(network_tab, "SSL Key:", "Select Unencrypted SSL key.pem file", ssl_key_var, 22, width=200, filetypes=[("*.pem *.crt *.key", "*.pem *.key")], singlerow=True, tooltiptxt="Select your unencrypted .pem SSL key file for https.\nCan be generated with OpenSSL.")
    makelabelentry(network_tab, "Password: ", password_var, 24, 200, padx=(100), singleline=True, tooltip="Require a Bearer API key for generation endpoints.\nNoScript mode is disabled when a key is set.")

    makelabelentry(network_tab, "Queue Limit:", queuelimit_var, row=30, width=50, padx=(120), singleline=True, tooltip="Maximum queued incoming requests.")
    makelabelentry(network_tab, "Max Req. Size (MB):", maxrequestsize_var, row=30, width=50, padx=(340), singleline=True, tooltip="Specify a max request payload size. Any requests to the server larger than this size will be dropped. Do not change if unsure.",labelpadx=210)
    makelabelentry(network_tab, "IP Rate Limiter (s):", ratelimit_var, row=34, width=50, padx=(120), singleline=True, tooltip="Rate limits each IP to allow a new request once per X seconds. Do not change if unsure.")
    makelabelentry(network_tab, "Request Timeout (s):", reqtimeout_var, row=34, width=50, padx=(340), singleline=True, tooltip="Timeout in seconds for HTTP requests",labelpadx=210)
    makelabelentry(network_tab, "Parallel Requests:", parallel_requests_var, row=38, width=50, padx=(120), singleline=True, tooltip="Allows multiple requests to be batched and executed in parallel.")
    parallel_total_context_entry, parallel_total_context_label = makelabelentry(network_tab, "Parallel Total Context:", parallel_total_context_var, row=38, width=80, padx=(340), singleline=True, tooltip="Optional total number of shared KV cache token cells for parallel requests. Leave blank to use the normal context size. Values below the normal context size are raised to that minimum.", labelpadx=210)

    def toggle_parallel_total_context(a=None,b=None,c=None):
        try:
            show_parallel_total_context = int(parallel_requests_var.get()) > 1
        except (TypeError, ValueError):
            show_parallel_total_context = False
        if show_parallel_total_context:
            parallel_total_context_entry.grid()
            parallel_total_context_label.grid()
        else:
            parallel_total_context_entry.grid_remove()
            parallel_total_context_label.grid_remove()
    parallel_requests_var.trace_add("write", toggle_parallel_total_context)
    toggle_parallel_total_context()


    def set_rpc_widgets_visible(widgets, visible):
        for widget in widgets:
            widget.grid() if visible else widget.grid_remove()

    def togglerpcmode(a,b,c):
        mode = rpcmode_var.get()
        set_rpc_widgets_visible((rpcepbox, rpceplbl), mode=="connect")
        set_rpc_widgets_visible((rpchostbox, rpchostlbl, rpcportbox, rpcportlbl,
                                 rpcdevicebox, rpcdevicelbl, rpccachelabel,
                                 rpccachebox, rpccachebutton), mode=="host")
        descriptions = {
            "connect": "Connect to one or more remote RPC endpoints (ip:port), comma separated",
            "host": "Run an RPC server that others can connect to. Disables local models and API.",
        }
        rpcdesc.configure(text=descriptions.get(mode, "RPC is disabled and will not be used"))
        update_runmode_gui()
    makelabelcombobox(network_tab, "RPC Mode:", rpcmode_var, row=40, padx=(100), width=90, command=togglerpcmode, tooltiptxt="RPC functionality to connect to remote RPC instances or host one, allowing GPUs to be shared over a network.", values=["disabled","connect","host"])
    rpcdesc = makelabel(network_tab, "RPC is disabled and will not be used", row=42)
    rpcepbox, rpceplbl = makelabelentry(network_tab, "RPC Endpoints: ", rpcendpoints_var, row=44, padx=(100), width=200, singleline=True,tooltip="Specify a comma separated list of remote RPC endpoints to connect to e.g. 127.0.0.1:5551,127.0.0.1:5552")
    rpchostbox, rpchostlbl = makelabelentry(network_tab, "RPC Host IP: ", rpc_host_var, row=46, width=150, padx=(100), singleline=True,tooltip="IP address for RPC server to listen on. Use 0.0.0.0 for all interfaces, 127.0.0.1 for localhost only.")
    rpcportbox, rpcportlbl = makelabelentry(network_tab, "RPC Host Port: ", rpc_port_var, row=46, width=100, padx=(360), singleline=True,tooltip=f"Port for RPC server to listen on. (default:{default_rpc_port})",labelpadx=260)
    rpcdevicebox, rpcdevicelbl = makelabelentry(network_tab, "RPC Devices: ", rpc_device_var, row=48, padx=(100), width=200, singleline=True,tooltip="Set specific devices to use for RPC server. Comma separated. Overrides normal RPC device choices.")
    rpccachelabel, rpccachebox, rpccachebutton = makefileentry(network_tab, "RPC Cache:", "Select RPC tensor cache directory", rpc_cache_dir_var, row=50, width=240, singlerow=True, dialog_type=2, tooltiptxt="Optional directory for caching large weight tensors received from RPC clients. Leave blank to disable caching. Cache files are never deleted; only use this with trusted clients.")


    # Horde Tab
    horde_tab = tabcontent["Online Worker"]
    makelabel(horde_tab, "AI Horde Worker:", 18,0,"Settings for embedded AI Horde worker").grid(pady=10)

    horde_name_entry,  horde_name_label = makelabelentry(horde_tab, "Horde Model Name:", horde_name_var, 20, 180,tooltip="The model name to be displayed on the AI Horde.")
    horde_gen_entry,  horde_gen_label = makelabelentry(horde_tab, "Gen. Length:", horde_gen_var, 21, 50,tooltip="The maximum amount to generate per request that this worker will accept jobs for.")
    horde_context_entry,  horde_context_label = makelabelentry(horde_tab, "Max Context:",horde_context_var, 22, 50,tooltip="The maximum context length that this worker will accept jobs for.\nIf 0, matches main context limit.")
    horde_apikey_entry,  horde_apikey_label = makelabelentry(horde_tab, "AI Horde API Key:",horde_apikey_var, 23, 180,tooltip="Your AI Horde API Key that you have registered.")
    horde_workername_entry,  horde_workername_label = makelabelentry(horde_tab, "Horde Worker Name:",horde_workername_var, 24, 180,tooltip="Your worker's name to be displayed.")
    horde_signup_link = makehyperlink(horde_tab, "Register AI Horde API Key", "https://aihorde.net/register", 25, columnspan=2)

    def togglehorde(a,b,c):
        horde_items = zip([horde_name_entry, horde_gen_entry, horde_context_entry, horde_apikey_entry, horde_workername_entry],
                          [horde_name_label, horde_gen_label, horde_context_label, horde_apikey_label, horde_workername_label])

        for item, label in horde_items:
            if usehorde_var.get() == 1:
                item.grid()
                label.grid()
            else:
                item.grid_remove()
                label.grid_remove()
        if usehorde_var.get() == 1:
            horde_signup_link.grid()
        else:
            horde_signup_link.grid_remove()
        if usehorde_var.get()==1 and (horde_name_var.get()=="koboldcpp" or horde_name_var.get()=="") and model_var.get()!="":
            basefile = os.path.basename(model_var.get())
            horde_name_var.set(sanitize_string(os.path.splitext(basefile)[0]))

    makecheckbox(horde_tab, "Configure for Horde", usehorde_var, 19, command=togglehorde,tooltiptxt="Enable the embedded AI Horde worker.")

    makelabel(horde_tab, "BeaverNet Worker:", 26,0,"Settings for embedded BeaverNet worker").grid(pady=10)
    beavernet_apikey_entry, beavernet_apikey_label = makelabelentry(horde_tab, "BeaverNet API Key:", beavernet_apikey_var, 28, 180, tooltip="Your BeaverNet provider API key.")
    beavernet_signup_link = makehyperlink(horde_tab, "Register BeaverNet API Key", "https://net.beaverai.org", 29, columnspan=2)

    def togglebeavernet(a,b,c):
        if usebeavernet_var.get() == 1:
            beavernet_apikey_entry.grid()
            beavernet_apikey_label.grid()
            beavernet_signup_link.grid()
        else:
            beavernet_apikey_entry.grid_remove()
            beavernet_apikey_label.grid_remove()
            beavernet_signup_link.grid_remove()

    makecheckbox(horde_tab, "Enable BeaverNet Worker", usebeavernet_var, 27, command=togglebeavernet, tooltiptxt="Share this KoboldCpp model through BeaverNet.")

    # Image Gen Tab

    images_tab = tabcontent["Image Gen"]
    makefileentry(images_tab, "Image Model:", "Select Image Gen Model File (safetensors/gguf)", sd_model_var, 1, width=280, singlerow=True, filetypes=[("*.safetensors *.gguf","*.safetensors *.gguf")], tooltiptxt="Select a .safetensors or .gguf Image Generation model file on disk to be loaded.")

    def togglesdlora(a,b,c):
        if sd_runtime_loras_var.get()==1:
            imglora1.grid_remove()
            imglora2.grid_remove()
            imglora3.grid_remove()
            imglora4.grid_remove()
            imglora5.grid_remove()
            imglora6.grid()
            imglora7.grid()
            imglora8.grid()
        else:
            imglora1.grid()
            imglora2.grid()
            imglora3.grid()
            imglora4.grid()
            imglora5.grid()
            imglora6.grid_remove()
            imglora7.grid_remove()
            imglora8.grid_remove()

    makelabelentry(images_tab, "Clamp Resolution (Hard):", sd_clamped_var, 14, 50, padx=(150),singleline=True,tooltip="Limit generation steps and output image size for shared use.\nSet to 0 to disable, otherwise value is clamped to the max size limit (min 512px).")
    makelabelentry(images_tab, "(Soft):", sd_clamped_soft_var, 14, 50, padx=(250),singleline=True,tooltip="Square image size restriction, to protect the server against memory crashes.\nAllows width-height tradeoffs, eg. 640 allows 640x640 and 512x768\nLeave at 0 for the default value: 832 for SD1.5/SD2, 1024 otherwise.",labelpadx=(210))
    makecheckbox(images_tab, "Runtime LoRAs", sd_runtime_loras_var, 14,command=togglesdlora, padx=(310), tooltiptxt="Allow using LoRAs in a directory dynamically (syntax is <lora:name:weight>)")

    makelabelentry(images_tab, "ImgThreads:" , sd_threads_var, 8, 40,padx=(275),singleline=True,tooltip="How many threads to use during image generation.\nIf left blank, uses same value as threads.",labelpadx=(195))
    makelabelcombobox(images_tab, "ImgGPU:" , sd_main_gpu_var, 8, width=70,padx=375,tooltiptxt="Which device to use for Image Gen?\nIf left blank or 'main', uses the main device.",labelpadx=320, values=sd_device_choices)
    sd_model_var.trace_add("write", gui_changed_modelfile)
    makelabelcombobox(images_tab, "Compress Weights: ", sd_quant_var, 8, width=(60), padx=(126), labelpadx=8, tooltiptxt="Quantizes the SD model weights to save memory.\nHigher levels save more memory, and cause more quality degradation.", values=sd_quant_choices)
    sd_quant_var.trace_add("write", changed_gpulayers_estimate)

    imglora1,imglora2,imglora3 = makefileentry(images_tab, "Image LoRAs:", "Select SD lora files to load",sd_lora_var, 20, width=160, singlerow=True, filetypes=[("*.safetensors *.gguf", "*.safetensors *.gguf")],tooltiptxt="Select multiple .safetensors or .gguf SD LoRA model files to be loaded. Should be unquantized!", multiple=True)
    imglora4,imglora5 = makelabelentry(images_tab, "Multiplier:" , sd_loramult_var, 20, 50,padx=(390),singleline=True,tooltip="What mutiplier value to apply the SD LoRA with.",labelpadx=(330))
    imglora6,imglora7,imglora8 = makefileentry(images_tab, "LoRA Dir:", "Select directory for runtime lora triggers",sd_lora_var, 20, width=280, singlerow=True, dialog_type=2,tooltiptxt="Select directory containing LoRAs that can be used at runtime.\nSyntax is <lora:name:weight>")

    makefileentry(images_tab, "Image LLM:", "Select image text encoder or LLM model file",sd_llm_var, 24, width=280, singlerow=True, filetypes=[("*.safetensors *.gguf","*.safetensors *.gguf")],tooltiptxt="Select a .safetensors or .gguf text encoder or LLM file for image generation.")
    makefileentry(images_tab, "Clip-1 File:", "Select First Clip model file",sd_clip1_var, 26, width=280, singlerow=True, filetypes=[("*.safetensors *.gguf","*.safetensors *.gguf")],tooltiptxt="Select a .safetensors Clip-1 file to be loaded.")
    makefileentry(images_tab, "Clip-2 File:", "Select Second Clip model file, or tokenizer",sd_clip2_var, 28, width=280, singlerow=True, filetypes=[("*.safetensors *.gguf *.json","*.safetensors *.gguf *.json")],tooltiptxt="Select a .safetensors Clip-2 file to be loaded, or tokenizer json.")
    makefileentry(images_tab, "PhotoMaker:", "Select Optional PhotoMaker model file (SDXL)",sd_photomaker_var, 30, width=280, singlerow=True, filetypes=[("*.safetensors *.gguf","*.safetensors *.gguf")],tooltiptxt="PhotoMaker is a model that allows face cloning.\nSelect a .safetensors PhotoMaker file to be loaded (SDXL only).")
    makefileentry(images_tab, "Upscaler:", "Select Optional Upscaling model file (ESRGAN)",sd_upscaler_var, 32, width=280, singlerow=True, filetypes=[("*.safetensors *.gguf *.pth","*.safetensors *.gguf *.pth")],tooltiptxt="Select an upscaler model file.\nCurrently only ESRGAN is supported.")


    sdvaeitem1,sdvaeitem2,sdvaeitem3 = makefileentry(images_tab, "Image VAE:", "Select Optional SD VAE file",sd_vae_var, 40, width=280, singlerow=True, filetypes=[("*.safetensors *.gguf", "*.safetensors *.gguf")],tooltiptxt="Select a .safetensors or .gguf SD VAE file to be loaded.")
    makefileentry(images_tab, "Audio VAE:", "Select Audio VAE file for LTX video gen",sd_audio_vae_var, 42, width=280, singlerow=True, filetypes=[("*.safetensors *.gguf","*.safetensors *.gguf")],tooltiptxt="Select an Audio VAE file for LTX video generation")

    def toggletaesd(a,b,c):
        if sd_vaeauto_var.get()==1:
            sdvaeitem1.grid_remove()
            sdvaeitem2.grid_remove()
            sdvaeitem3.grid_remove()
        else:
            if not sdvaeitem1.grid_info() or not sdvaeitem2.grid_info() or not sdvaeitem3.grid_info():
                sdvaeitem1.grid()
                sdvaeitem2.grid()
                sdvaeitem3.grid()
    makecheckbox(images_tab, "Automatic VAE (TAE SD)", sd_vaeauto_var, 44,command=toggletaesd,tooltiptxt="Replace VAE with TAESD. May fix bad VAE.")
    makelabelcombobox(images_tab, "Conv2D Direct:", sd_convdirect_var, row=44, labelpadx=(220), padx=(310), width=90, tooltiptxt="Use Conv2D Direct operation. May save memory or improve performance.\nMight crash if not supported by the backend.\n", values=sd_convdirect_choices)
    makelabelentry(images_tab, "VAE Tiling Threshold:", sd_tiled_vae_var, 46, 50, padx=(144),singleline=True,tooltip="Enable VAE Tiling for images above this size, to save memory.\nSet to 0 to disable VAE tiling.")
    makecheckbox(images_tab, "SD Flash Attention", sd_flash_attention_var, 46,padx=(230), tooltiptxt="Enable Flash Attention for image diffusion. May save memory or improve performance.")
    makecheckbox(images_tab, "Model Offload", sd_offload_cpu_var, 50,padx=8, tooltiptxt="Offload image weights in RAM to save VRAM, swap into VRAM when needed.")
    makelabelcombobox(images_tab, "VAE dev:", sd_vae_device_var, 50,labelpadx=(140),padx=(200), width=70, tooltiptxt="Change VAE device for image generation.", values=sd_device_choices)
    makelabelcombobox(images_tab, "CLIP dev:", sd_clip_device_var, 50,labelpadx=(280),padx=340, width=70, tooltiptxt="Change CLIP / T5 / LLM device for image generation.", values=sd_device_choices)
    makelabelentry(images_tab, "VRAM Limiter (MB):", sd_vram_limit_var, 60, 50, padx=(144),singleline=True,tooltip="If set, prevent VRAM usage from image gen from using more than this many MB.")


    # audio tab
    audio_tab = tabcontent["Audio"]
    makefileentry(audio_tab, "Transcriber:", "Select Whisper or Audio.cpp Transcription Model", whisper_model_var, 1, width=280, singlerow=True, filetypes=[("*.bin *.gguf","*.bin *.gguf")], tooltiptxt="Select a Whisper .bin or Audio.cpp ASR .gguf for speech-to-text, or a SheetSage2 .gguf for music-to-ABC transcription.")
    whisper_model_var.trace_add("write", gui_changed_modelfile)
    makefileentry(audio_tab, "STT Aligner:", "Optional Qwen3 or MMS Forced Aligner GGUF", transcribe_aligner_var, 2, width=280, singlerow=True, filetypes=[("*.gguf","*.gguf")], tooltiptxt="Optional Qwen3 or MMS Forced Aligner model used for word timestamps.")
    transcribe_aligner_var.trace_add("write", gui_changed_modelfile)
    makefileentry(audio_tab, "TTS Model:", "Select TTS GGUF Model File", tts_model_var, 3, width=280, singlerow=True, filetypes=[("*.gguf","*.gguf")], tooltiptxt="Select a TTS GGUF model file on disk to be loaded for Narration.")
    tts_model_var.trace_add("write", gui_changed_modelfile)
    makelabelentry(audio_tab, "TTS Threads:" , tts_threads_var, 5, 50,padx=100,singleline=True,tooltip="How many threads to use during TTS generation.\nIf left blank, uses same value as threads.")
    makelabelentry(audio_tab, "TTS Max Words:" , ttsmaxlen_var, 5, 50,padx=300,singleline=True,tooltip="Max allowed words to generate per TTS request.", labelpadx=190)
    makecheckbox(audio_tab, "TTS Use GPU", ttsgpu_var, 9, 0,tooltiptxt="Uses the GPU for TTS on supported model architectures.")
    ttsgpu_var.trace_add("write", gui_changed_modelfile)
    makefileentry(audio_tab, "TTS Extra Model (Required for some models):", "Select Auxiliary TTS GGUF Model File", wavtokenizer_var, 11, width=280, filetypes=[("*.gguf","*.gguf")], tooltiptxt="Select the WavTokenizer used by OuteTTS or the audio projector (mmproj) used by llama.cpp TTS models.")
    wavtokenizer_var.trace_add("write", gui_changed_modelfile)
    makefileentry(audio_tab, "TTS Voices Dir:", "Select directory containing voices for voice cloning", tts_dir_var, 20, width=280, singlerow=True, dialog_type=2, tooltiptxt="Select directory containing voices for voice cloning")

    makefileentry(audio_tab, "MusicLLM:", "Select music LLM model (ACE-Step LM or YuE2 main GGUF)", musicllm_var, 30, width=280, singlerow=True, dialog_type=0, tooltiptxt="Select an ACE-Step LM or YuE2 main GGUF model")
    makefileentry(audio_tab, "MusicEmbeds:", "Select music embedding model (e.g Qwen3-Embedding-0.6B)", musicembeddings_var, 32, width=280, singlerow=True, dialog_type=0, tooltiptxt="Select music embedding model (e.g Qwen3-Embedding-0.6B)")
    makefileentry(audio_tab, "MusicDiffuser:", "Select music diffusion (DiT) model (e.g acestep-v15-turbo)", musicdiffusion_var, 34, width=280, singlerow=True, dialog_type=0, tooltiptxt="Select music diffusion (DiT) model (e.g acestep-v15-turbo)")
    makefileentry(audio_tab, "MusicVAE:", "Select music VAE model (including YuE2 VAE GGUF)", musicvae_var, 36, width=280, singlerow=True, dialog_type=0, tooltiptxt="Select the music VAE; YuE2 requires its VAE GGUF")
    makecheckbox(audio_tab, "Music Low VRAM", musiclowvram_var, 38, 0,tooltiptxt="Unload music models when not in use.")

    agent_tab = tabcontent["Agent"]
    makecheckbox(agent_tab, "Launch KoboldCpp Agent", agent_var, 1, 0, tooltiptxt="Open the local tool-using agent in a new terminal after the KoboldCpp API is ready.")
    makefileentry(agent_tab, "Load Agent Session:", "Select a KoboldCpp Agent JSON save file", agent_load_var, 3, width=280, filetypes=[("JSON save file", "*.json")], tooltiptxt="Load the agent's conversation, working directory, and runtime settings from a JSON save file.")

    admin_tab = tabcontent["Admin"]
    def toggleadmin(a,b,c):
        if admin_var.get()==1 and admin_dir_var.get()=="":
            autopath = os.path.realpath(__file__)
            if getattr(sys, 'frozen', False):
                autopath = sys.executable
            autopath = os.path.dirname(autopath)
            admin_dir_var.set(autopath)
        if admin_var.get()==1:
            router_mode_box.grid()
        else:
            router_mode_box.grid_remove()
        togglerouter(1,1,1)

    def togglerouter(a,b,c):
        if router_mode_var.get()==1 and admin_var.get()==1:
            autoswap_mode_box.grid()
        else:
            autoswap_mode_box.grid_remove()
        toggleautoswap(1,1,1)

    def toggleautoswap(a,b,c):
        if autoswap_mode_var.get()==1 and router_mode_var.get()==1 and admin_var.get()==1:
            autoswap_threshold_entry.grid()
            autoswap_threshold_label.grid()
        else:
            autoswap_threshold_entry.grid_remove()
            autoswap_threshold_label.grid_remove()

    makecheckbox(admin_tab, "Enable Model Administration", admin_var, 1, 0, command=toggleadmin,tooltiptxt="Enable a admin server, allowing you to remotely relaunch and swap models and configs.")
    makelabelentry(admin_tab, "Admin Password:" , admin_password_var, 3, 150,padx=(120),singleline=True,tooltip="Require a password to access admin functions. You are strongly advised to use one for publically accessible instances!")
    makefileentry(admin_tab, "Config Directory (Required):", "Select directory containing .gguf or .kcpps files to relaunch from", admin_dir_var, 5, width=280, dialog_type=2, tooltiptxt="Specify a directory to look for .kcpps configs in, which can be used to swap models.")
    makefileentry(admin_tab, "Base config .kcpps (Optional, for reloading):", "", baseconfig_var, 7, width=280, dialog_type=0, tooltiptxt="Specify a base .kcpps config to apply, if no custom base config is selected during a model swap.")
    makelabelentry(admin_tab, "Auto Unload Timeout:" , admin_unload_timeout_var, 17, 70,padx=(150),singleline=True,tooltip="Set an idle timeout in seconds after which KoboldCpp will automatically unload the current model.")
    makecheckbox(admin_tab, "SingleInstance Mode", singleinstance_var, 19, 0,tooltiptxt="Allows this server to be shut down by another KoboldCpp instance with singleinstance starting on the same port.")
    router_mode_box = makecheckbox(admin_tab, "Router Mode", router_mode_var, 31, 0, command=togglerouter, tooltiptxt="Router mode uses a reverse proxy router, allowing you to easily hotswap models and configs within a single request. Requires admin mode.")
    autoswap_mode_box = makecheckbox(admin_tab, "Autoswap Mode", autoswap_mode_var, 33, 0, command=toggleautoswap, tooltiptxt="Autoswap mode builds on router mode to allow switching of model types within the same config automatically. Requires admin mode and router mode. All models desired must be defined within the same config.")
    autoswap_threshold_entry, autoswap_threshold_label = makelabelentry(admin_tab, "Autoswap Threshold (MB):", autoswap_threshold_var, 35, 70, padx=(180), singleline=True, tooltip="Model families at or below this combined file size remain loaded as sidecars. Only one model family above the threshold is loaded at a time.")

    def kcpp_export_template():
        nonlocal kcpp_exporting_template
        kcpp_exporting_template = True
        export_vars()
        kcpp_exporting_template = False
        savdict = json.loads(json.dumps(args.__dict__,indent=2))
        for key in deprecated_keys:
            savdict.pop(key, None)  # avoids KeyError if missing
        file_type = [("KoboldCpp LaunchTemplate", "*.kcppt")]
        #remove blacklisted fields
        savdict = convert_args_to_template(savdict)
        filename = zentk_asksaveasfilename(filetypes=file_type, defaultextension=".kcppt")
        if not filename:
            return
        filenamestr = str(filename).strip()
        if not filenamestr.endswith(".kcppt"):
            filenamestr += ".kcppt"
        file = open(filenamestr, 'w')
        file.write(json.dumps(savdict,indent=2))
        file.close()
        pass

    # extra tab
    extra_tab = tabcontent["Extra"]
    makelabel(extra_tab, "Extract KoboldCpp Files", 3, 0,tooltiptxt="Unpack KoboldCpp to a local directory to modify its files. You can also launch via koboldcpp.py for faster startup.")
    ctk.CTkButton(extra_tab , text = "Unpack KoboldCpp To Folder", command = unpack_to_dir ).grid(row=3,column=0, stick="w", padx=(210), pady=2)
    makelabel(extra_tab, "Export as .kcppt template", 4, 0,tooltiptxt="Creates a KoboldCpp launch template for others to use.\nEmbeds JSON files directly into exported file when saving.\nWhen loaded, forces the backend to be automatically determined.\nWarning! Not recommended for beginners!")
    ctk.CTkButton(extra_tab , text = "Generate LaunchTemplate", command = kcpp_export_template ).grid(row=4,column=0, stick="w", padx=(210), pady=2)
    makelabel(extra_tab, "Analyze GGUF/Safetensors File", 6, 0,tooltiptxt="Reads the metadata, weight types and tensor names in any GGUF or safetensors file.")
    ctk.CTkButton(extra_tab , text = "Analyze Model", command = analyze_gguf_model_wrapper ).grid(row=6,column=0, stick="w", padx=(210), pady=2)
    if os.name == 'nt':
        makelabel(extra_tab, "File Extensions Handler", 10, 0,tooltiptxt="Makes KoboldCpp the default handler for .kcpps, .kcppt, .ggml and .gguf files.")
        ctk.CTkButton(extra_tab , text = "Register", width=90, command = register_koboldcpp ).grid(row=10,column=0, stick="w", padx= (210), pady=2)
        ctk.CTkButton(extra_tab , text = "Unregister", width=90, command = unregister_koboldcpp ).grid(row=10,column=0, stick="w", padx= (304), pady=2)
    if sys.platform == "linux":
        def togglezenity(a,b,c):
            global zenity_permitted
            zenity_permitted = (nozenity_var.get()==0)
        makecheckbox(extra_tab, "Use Classic FilePicker", nozenity_var, 20, tooltiptxt="Use the classic TKinter file picker instead.")
        nozenity_var.trace_add("write", togglezenity)

    extra_terminal_process = None
    def stdout_has_terminal():
        try:
            return bool(sys.stdout and sys.stdout.isatty())
        except Exception:
            return False
    def showtermlogs():
        nonlocal extra_terminal_process
        try:
            if extra_terminal_process and extra_terminal_process.poll() is None:
                print("Error: Secondary terminal already running.")
                return
            if sys.platform == "linux":
                # Create an unnamed pipe, launch a terminal that reads from the read-end FD
                r, w = os.pipe()
                extra_terminal_process = subprocess.Popen(["xterm", "-hold","-e", f"bash -c 'cat <&{r}'"], pass_fds=[r])
                writer = os.fdopen(w, "w", buffering=1)
                redirector = StdoutRedirector(writer)
                sys.stdout = redirector
                print("--- Secondary Linux Terminal Active ---")
            else:
                print("Error: Secondary Terminal Not Supported on this Platform")
        except Exception as e:
            print(f"Spawn Extra Terminal Failed: {e}")
    if sys.platform == "linux":
        makelabel(extra_tab, "Spawn Terminal Logs", 12, 0,tooltiptxt="A simple terminal logger that duplicates the command line output.")
        ctk.CTkButton(extra_tab , text = "Spawn Terminal", command = showtermlogs ).grid(row=12,column=0, stick="w", padx= 210, pady=2)

    # refresh
    runopts_var.trace_add("write", changerunmode)
    update_runmode_gui()
    togglerope(1,1,1)
    toggleflashattn(1,1,1)
    togglectxshift(1,1,1)
    togglesmartcache(1,1,1)
    togglehorde(1,1,1)
    togglebeavernet(1,1,1)
    toggletaesd(1,1,1)
    togglesdlora(1,1,1)
    togglejinja(1,1,1)
    toggleadmin(1,1,1)
    updatejinjathinktoggle(1,1,1)
    updategendefaults(1,1,1)
    togglerpcmode(1,1,1)
    global runmode_untouched
    runmode_untouched = True

    # launch
    def guilaunch():
        if model_var.get() == "" and sd_model_var.get() == "" and whisper_model_var.get() == "" and tts_model_var.get() == "" and embeddings_model_var.get() == "" and musicdiffusion_var.get() == "" and musicllm_var.get() == "" and nomodel.get()!=1 and rpcmode_var.get()!="host":
            # prevent launch without at least one valid model
            givehelp = show_gui_yesnobox("No Models Selected","Error: You need to load at least one AI model to continue.\n\nDo you want help finding a model?")
            if givehelp == 'yes':
                display_help()
            return
        nonlocal nextstate
        nextstate = 1
        root.withdraw()
        root.quit()
        pass

    def export_vars():
        nonlocal kcpp_exporting_template
        args.threads =  (get_default_threads() if threads_var.get()=="" else int(threads_var.get()))
        args.usemlock   = usemlock.get() == 1
        args.debugmode  = debugmode.get()
        args.launch     = launchbrowser.get()==1
        args.highpriority = highpriority.get()==1
        args.usedirectio = usedirectio.get()==1
        args.usemmap = (usemmap.get()==1 and not args.usedirectio)
        args.smartcontext = smartcontext_var.get()==1
        args.noflashattention = flashattention_var.get()==0
        args.noshift = contextshift_var.get()==0
        args.nofastforward = fastforward_var.get()==0
        args.noswa = swa_var.get()==0
        args.swapadding = int(swa_padding_var.get()) if swa_padding_var.get()!="" else swa_padding_default
        args.smartcache = (0 if smartcache_var.get()!=1 else tryparseint(smartcacheslots_var.get(), savestate_limit_default))
        args.remotetunnel = remotetunnel_var.get()==1
        args.foreground = keepforeground.get()==1
        args.cli = terminalonly.get()==1
        args.quiet = quietmode.get()==1
        args.nocertify = nocertifymode.get()==1
        args.nomodel = nomodel.get()==1
        qkvopt = quantkv_text[quantkv_var.get()].lower() if (quantkv_var.get()>=0 and quantkv_var.get() < len(quantkv_text)) else "f16"
        args.quantkv = qkvopt
        args.lowvram = lowvram_var.get()==1
        args.no_op_offload = no_op_offload_var.get()==1
        args.nommq = mmq_var.get()==0
        args.splitmode = splitmode_var.get() if splitmode_var.get() in splitmode_choices else splitmode_choices[0]
        args.vkfamaxkvpersplit = tryparseint(vk_fa_max_kv_per_split_var.get(), 4096)
        args.vkfaminqueryrows = tryparseint(vk_fa_min_query_rows_var.get(), 64)
        if not 0 <= args.vkfamaxkvpersplit <= 0xFFFFFFFF:
            raise ValueError("Vulkan FA max KV positions per split must be between 0 and 4294967295")
        if not 1 <= args.vkfaminqueryrows <= 0xFFFFFFFF:
            raise ValueError("Vulkan FA minimum query rows must be between 1 and 4294967295")
        args.vkfasubmiteachsplit = vk_fa_submit_each_split_var.get() == 1
        args.vkfadiagnostics = vk_fa_diagnostics_var.get() == 1

        gpuchoiceidx = 0
        args.usecpu = False
        args.usevulkan = None
        args.usecuda = None
        args.noavx2 = False
        args.failsafe = False
        if gpu_choice_var.get()!="All":
            gpuchoiceidx = int(gpu_choice_var.get())
        if runopts_var.get() == "Use CUDA" or runopts_var.get() == "Use hipBLAS (ROCm)":
            if gpu_choice_var.get()=="All":
                args.usecuda = ["normal"]
            else:
                args.usecuda = ["normal",str(gpuchoiceidx)]
        if runopts_var.get() == "Use Vulkan" or runopts_var.get() == "Use Vulkan (Old CPU)" or runopts_var.get() == "Use Vulkan (Older CPU)":
            if gpu_choice_var.get()=="All":
                args.usevulkan = []
            else:
                args.usevulkan = [int(gpuchoiceidx)]
            if runopts_var.get() == "Use Vulkan (Old CPU)":
                args.noavx2 = True
            elif runopts_var.get() == "Use Vulkan (Older CPU)":
                args.noavx2 = True
                args.failsafe = True

        args.gpulayers = (-1 if gpulayers_var.get()=="" else int(gpulayers_var.get()))
        args.autofitpadding = (default_autofit_padding if autofit_padding_var.get()=="" else int(autofit_padding_var.get()))
        if runopts_var.get()=="Use CPU":
            args.usecpu = True
        if runopts_var.get()=="Use CPU (Old CPU)":
            args.noavx2 = True
            args.usecpu = True
        if runopts_var.get()=="Failsafe Mode (Older CPU)":
            args.noavx2 = True
            args.usecpu = True
            args.usemmap = False
            args.usedirectio = False
            args.failsafe = True
        args.tensor_split = None
        if tensor_split_str_vars.get()!="":
            tssv = tensor_split_str_vars.get()
            if "," in tssv:
                args.tensor_split = [float(x) for x in tssv.split(",")]
            else:
                args.tensor_split = [float(x) for x in tssv.split(" ")]
        args.draftgpusplit = None
        if draftgpusplit_str_vars.get()!="":
            tssv = draftgpusplit_str_vars.get()
            if "," in tssv:
                args.draftgpusplit = [float(x) for x in tssv.split(",")]
            else:
                args.draftgpusplit = [float(x) for x in tssv.split(" ")]

        args.maingpu = -1 if maingpu_var.get()=="" else int(maingpu_var.get())
        args.blasthreads = None if blas_threads_var.get()=="" else int(blas_threads_var.get())
        args.device = deviceoverride_var.get()
        args.batchsize = int(batchsize_values[int(blas_size_var.get())])
        args.ubatchsize = int(batchsize_values[int(ubatch_size_var.get())])
        args.autofit = autofit_var.get() == 1
        args.contextsize = int(contextsize_text[context_var.get()])
        if customrope_var.get()==1:
            if manualrope_var.get()==1:
                args.ropeconfig = [tryparsefloat(customrope_scale.get(), 1.0), tryparsefloat(customrope_base.get(), 10000.0)]
                args.overridenativecontext = 0
            else:
                args.ropeconfig = [0.0, 10000.0]
                args.overridenativecontext = tryparseint(customrope_nativectx.get(), default_native_ctx)
        else:
            args.ropeconfig = [0.0, 10000.0]
            args.overridenativecontext = 0
        args.moeexperts = int(moeexperts_var.get()) if moeexperts_var.get()!="" else -1
        args.moecpu = int(moecpu_var.get()) if moecpu_var.get()!="" else 0
        args.lazy_mode = lazy_mode_var.get()
        args.moe_cache_mib = int(moe_cache_mib_var.get()) if moe_cache_mib_var.get() != "" else 0
        if not 0 <= args.moe_cache_mib <= 2147483647:
            raise ValueError("MoE Cache MiB must be between 0 and 2147483647")
        args.ffncpu = int(ffncpu_var.get()) if ffncpu_var.get()!="" else 0
        args.defaultgenamt = int(defaultgenamt_var.get()) if defaultgenamt_var.get()!="" else default_genlen
        args.genlimit = int(genlimit_var.get()) if genlimit_var.get()!="" else 0
        args.nobostoken = (nobostoken_var.get()==1)
        args.jinja = (jinja_var.get()==1)
        args.jinja_kwargs = jinja_kwargs_var.get()  if jinja_kwargs_var.get() != "" else ""
        args.jinjatemplate = jinjatemplate_var.get() if jinjatemplate_var.get() != "" else ""
        args.enableguidance = (enableguidance_var.get()==1)
        args.overridekv = None if override_kv_var.get() == "" else override_kv_var.get()
        args.overridetensors = None if override_tensors_var.get() == "" else override_tensors_var.get()
        args.chatcompletionsadapter = "AutoGuess" if chatcompletionsadapter_var.get() == "" else chatcompletionsadapter_var.get()
        try:
            if kcpp_exporting_template and isinstance(args.chatcompletionsadapter, str) and args.chatcompletionsadapter!="" and os.path.exists(args.chatcompletionsadapter):
                print("Embedding chat completions adapter...")   # parse and save embedded preload story
                with open(args.chatcompletionsadapter, 'r', encoding='utf-8', errors='ignore') as f:
                    args.chatcompletionsadapter = json.load(f)
        except Exception:
            pass

        args.model_param = None if model_var.get() == "" else model_var.get()
        args.lora = None if lora_var.get() == "" else ([lora_var.get()])
        args.loramult = (float(loramult_var.get()) if loramult_var.get()!="" else 1.0)
        pls_str_or_obj = None if preloadstory_var.get() == "" else preloadstory_var.get()
        if pls_str_or_obj and isinstance(pls_str_or_obj,str):
            try:
                temp = json.loads(pls_str_or_obj)
                pls_str_or_obj = temp
            except Exception:
                pass
        args.preloadstory = pls_str_or_obj
        args.savedatafile = None if savedatafile_var.get() == "" else savedatafile_var.get()
        args.mcpfile = None if mcpfile_var.get() == "" else mcpfile_var.get()
        args.downloaddir = download_dir_var.get()
        try:
            if kcpp_exporting_template and isinstance(args.preloadstory, str) and args.preloadstory!="" and os.path.exists(args.preloadstory):
                print("Embedding preload story...")   # parse and save embedded preload story
                with open(args.preloadstory, 'r', encoding='utf-8', errors='ignore') as f:
                    args.preloadstory = json.load(f)
        except Exception:
            pass
        args.mmproj = None if mmproj_var.get() == "" else mmproj_var.get()
        args.mmprojcpu = (mmprojcpu_var.get()==1)
        args.visionmaxres = int(visionmaxres_var.get()) if visionmaxres_var.get()!="" else default_visionmaxres
        args.visionmintokens = int(vision_min_tokens_var.get()) if vision_min_tokens_var.get()!="" else -1
        args.visionmaxtokens = int(vision_max_tokens_var.get()) if vision_max_tokens_var.get()!="" else -1
        args.draftmodel = None if draftmodel_var.get() == "" else draftmodel_var.get()
        args.draftamount = int(draftamount_var.get()) if draftamount_var.get()!="" else default_draft_amount
        args.draftgpulayers = int(draftgpulayers_var.get()) if draftgpulayers_var.get()!="" else 999
        args.usemtp = usemtp_var.get() == 1

        args.ssl = None if (ssl_cert_var.get() == "" or ssl_key_var.get() == "") else ([ssl_cert_var.get(), ssl_key_var.get()])
        args.password = None if (password_var.get() == "") else (password_var.get())

        args.port_param = defaultport if port_var.get()=="" else int(port_var.get())
        args.port = args.port_param
        args.host = host_var.get()
        args.queuelimit = int(queuelimit_var.get()) if queuelimit_var.get()!="" else queue_concurrent_limit
        args.multiplayer = (multiplayer_var.get()==1)
        args.websearch = (websearch_var.get()==1)
        args.maxrequestsize = int(maxrequestsize_var.get()) if maxrequestsize_var.get()!="" else 32
        args.ratelimit = int(ratelimit_var.get()) if ratelimit_var.get()!="" else 0
        args.reqtimeout = int(reqtimeout_var.get()) if reqtimeout_var.get()!="" else 0
        if not args.reqtimeout:
            args.reqtimeout = default_reqtimeout
        args.parallelrequests = int(parallel_requests_var.get()) if parallel_requests_var.get()!="" else 1
        args.paralleltotalcontext = int(parallel_total_context_var.get()) if parallel_total_context_var.get()!="" else 0

        args.rpcmode = rpcmode_var.get() if rpcmode_var.get() else "disabled"
        args.rpchost = rpc_host_var.get() if (args.rpcmode=="host" and rpc_host_var.get()) else "0.0.0.0"
        args.rpcport = int(rpc_port_var.get()) if (args.rpcmode=="host" and rpc_port_var.get()) else default_rpc_port
        args.rpctargets = rpcendpoints_var.get() if (args.rpcmode=="connect" and rpcendpoints_var.get()) else ""
        args.rpcdevice = rpc_device_var.get() if (args.rpcmode=="host" and rpc_device_var.get()) else ""
        args.rpccache = rpc_cache_dir_var.get() if args.rpcmode=="host" else ""

        if usehorde_var.get() != 0:
            args.hordemodelname = horde_name_var.get()
            args.hordegenlen = tryparseint(horde_gen_var.get(), maxhordelen)
            args.hordemaxctx = tryparseint(horde_context_var.get(), maxhordectx)
            if horde_apikey_var.get()!="" and horde_workername_var.get()!="":
                args.hordekey = horde_apikey_var.get()
                args.hordeworkername = horde_workername_var.get()

        args.beavernetkey = beavernet_apikey_var.get() if usebeavernet_var.get() != 0 else ""

        args.sdmodel = sd_model_var.get() if sd_model_var.get() != "" else ""
        args.sdflashattention = True if sd_flash_attention_var.get()==1 else False
        args.sdoffloadcpu = True if sd_offload_cpu_var.get()==1 else False
        args.sdvaedevice = sd_resolve_device(sd_vae_device_var.get())
        args.sdclipdevice = sd_resolve_device(sd_clip_device_var.get())
        args.sdthreads = (0 if sd_threads_var.get()=="" else int(sd_threads_var.get()))
        args.sdvramlimit = (0 if sd_vram_limit_var.get()=="" else int(sd_vram_limit_var.get()))
        args.sdclamped = max(0, tryparseint(sd_clamped_var.get(), 0))
        args.sdclampedsoft = max(0, tryparseint(sd_clamped_soft_var.get(), 0))
        args.sdtiledvae = (default_vae_tile_threshold if sd_tiled_vae_var.get()=="" else int(sd_tiled_vae_var.get()))
        if sd_vaeauto_var.get()==1:
            args.sdvaeauto = True
            args.sdvae = ""
        else:
            args.sdvaeauto = False
            args.sdvae = ""
            if sd_vae_var.get() != "":
                args.sdvae = sd_vae_var.get()
        args.sdaudiovae = sd_audio_vae_var.get() if sd_audio_vae_var.get() != "" else ""
        args.sdconvdirect = sd_convdirect_option(sd_convdirect_var.get())
        args.sdllm = sd_llm_var.get() if sd_llm_var.get() != "" else ""
        args.sdclip1 = sd_clip1_var.get() if sd_clip1_var.get() != "" else ""
        args.sdclip2 = sd_clip2_var.get() if sd_clip2_var.get() != "" else ""
        args.sdphotomaker = sd_photomaker_var.get() if sd_photomaker_var.get() != "" else ""
        args.sdupscaler = sd_upscaler_var.get()  if sd_upscaler_var.get() != "" else ""
        args.sdquant = sd_quant_option(sd_quant_var.get())
        args.sdlora = [item.strip() for item in sd_lora_var.get().split("|") if item]
        # XXX the user may have used '|' since it's used for the LoRAs
        args.sdloramult = sanitize_lora_multipliers(re.split(r"[ |]+", sd_loramult_var.get()))
        args.sdmaingpu = sd_resolve_device(sd_main_gpu_var.get())
        args.gendefaults = gen_defaults_var.get()  if gen_defaults_var.get() != "" else ""
        args.reasoningeffort = "default" # already incorporated into the editable generation defaults
        args.gendefaultsoverwrite = (gen_defaults_overwrite_var.get()==1)
        args.transcribemodel = whisper_model_var.get() if whisper_model_var.get() != "" else ""
        args.transcribealigner = transcribe_aligner_var.get() if transcribe_aligner_var.get() != "" else ""
        args.embeddingsmodel = embeddings_model_var.get()  if embeddings_model_var.get() != "" else ""
        args.embeddingsmaxctx = (0 if embeddings_ctx_var.get()=="" else int(embeddings_ctx_var.get()))
        args.embeddingsgpu = (embeddings_gpu_var.get()==1)

        args.ttsthreads = (0 if tts_threads_var.get()=="" else int(tts_threads_var.get()))
        args.ttsmaxlen = (default_ttsmaxlen if ttsmaxlen_var.get()=="" else int(ttsmaxlen_var.get()))
        args.ttsgpu = (ttsgpu_var.get()==1)
        if tts_model_var.get() != "":
            args.ttsmodel = tts_model_var.get()
            args.ttswavtokenizer = wavtokenizer_var.get()
            args.ttsdir = tts_dir_var.get()
        else:
            args.ttsmodel = ""
            args.ttswavtokenizer = ""
            args.ttsdir = ""

        args.musicllm = musicllm_var.get()
        args.musicembeddings = musicembeddings_var.get()
        args.musicdiffusion = musicdiffusion_var.get()
        args.musicvae = musicvae_var.get()
        args.musiclowvram = musiclowvram_var.get()==1

        args.admin = (admin_var.get()==1 and not args.cli)
        args.agent = agent_var.get()==1
        args.agentload = agent_load_var.get()
        args.admindir = admin_dir_var.get()
        args.adminpassword = admin_password_var.get()
        args.singleinstance = (singleinstance_var.get()==1)
        args.routermode = (router_mode_var.get()==1 and admin_var.get()==1)
        args.autoswapmode = (autoswap_mode_var.get()==1 and router_mode_var.get()==1 and admin_var.get()==1)
        args.autoswapthreshold = (default_autoswap_threshold if autoswap_threshold_var.get()=="" else max(0, int(autoswap_threshold_var.get())))
        args.baseconfig = baseconfig_var.get()
        args.adminunloadtimeout = (0 if admin_unload_timeout_var.get()=="" else int(admin_unload_timeout_var.get()))
        args.showgui = False #prevent showgui from leaking into configs, its cli only

    def import_vars(mydict):
        global importvars_in_progress
        importvars_in_progress = True
        mydict = convert_invalid_args(mydict)

        if "threads" in mydict:
            threads_var.set(mydict["threads"])
        usemlock.set(1 if "usemlock" in mydict and mydict["usemlock"] else 0)
        if "debugmode" in mydict:
            debugmode.set(mydict["debugmode"])
        launchbrowser.set(1 if "launch" in mydict and mydict["launch"] else 0)
        highpriority.set(1 if "highpriority" in mydict and mydict["highpriority"] else 0)
        usedirectio.set(1 if (("usedirectio" in mydict and mydict["usedirectio"]) or ("directio" in mydict and mydict["directio"])) else 0)
        usemmap.set(1 if "usemmap" in mydict and mydict["usemmap"] and not usedirectio.get() else 0)
        smartcontext_var.set(1 if "smartcontext" in mydict and mydict["smartcontext"] else 0)
        flashattention_var.set(0 if "noflashattention" in mydict and mydict["noflashattention"] else 1)
        contextshift_var.set(0 if "noshift" in mydict and mydict["noshift"] else 1)
        fastforward_var.set(0 if "nofastforward" in mydict and mydict["nofastforward"] else 1)
        swa_var.set(0 if "noswa" in mydict and mydict["noswa"] else 1)
        swa_padding_var.set(mydict["swapadding"] if ("swapadding" in mydict) else swa_padding_default)
        smartcache_var.set(1 if "smartcache" in mydict and mydict["smartcache"] else 0)
        smartcacheslots_var.set(mydict["smartcache"] if ("smartcache" in mydict and mydict["smartcache"] and int(mydict["smartcache"])>1) else savestate_limit_default)
        remotetunnel_var.set(1 if "remotetunnel" in mydict and mydict["remotetunnel"] else 0)
        keepforeground.set(1 if "foreground" in mydict and mydict["foreground"] else 0)
        terminalonly.set(1 if "cli" in mydict and mydict["cli"] else 0)
        quietmode.set(1 if "quiet" in mydict and mydict["quiet"] else 0)
        nocertifymode.set(1 if "nocertify" in mydict and mydict["nocertify"] else 0)
        nomodel.set(1 if "nomodel" in mydict and mydict["nomodel"] else 0)
        lowvram_var.set(1 if "lowvram" in mydict and mydict["lowvram"] else 0)
        no_op_offload_var.set(1 if mydict.get("no_op_offload", False) else 0)
        fa_max_kv = tryparseint(mydict.get("vkfamaxkvpersplit", 4096), 4096)
        if not 0 <= fa_max_kv <= 0xFFFFFFFF:
            fa_max_kv = 4096
        fa_min_rows = tryparseint(mydict.get("vkfaminqueryrows", 64), 64)
        if not 1 <= fa_min_rows <= 0xFFFFFFFF:
            fa_min_rows = 64
        vk_fa_max_kv_per_split_var.set(str(fa_max_kv))
        vk_fa_min_query_rows_var.set(str(fa_min_rows))
        vk_fa_submit_each_split_var.set(1 if tryparseint(mydict.get("vkfasubmiteachsplit", True), 1) else 0)
        vk_fa_diagnostics_var.set(1 if tryparseint(mydict.get("vkfadiagnostics", False), 0) else 0)
        if "quantkv" in mydict:
            qkvstr = str(mydict["quantkv"]).lower()
            qkvval = 0
            if qkvstr=="bf16" or qkvstr=="3": #migration for old index based values
                qkvval = 1
            elif qkvstr=="q8_0" or qkvstr=="1":
                qkvval = 2
            elif qkvstr=="q5_1":
                qkvval = 3
            elif qkvstr=="q4_0" or qkvstr=="2":
                qkvval = 4
            quantkv_var.set(qkvval)
        if "usecuda" in mydict and mydict["usecuda"] is not None:
            if cublas_option is not None or hipblas_option is not None:
                if cublas_option:
                    runopts_var.set(cublas_option)
                elif hipblas_option:
                    runopts_var.set(hipblas_option)
                gpu_choice_var.set("All")
                for g in range(4):
                    if str(g) in mydict["usecuda"]:
                        gpu_choice_var.set(str(g))
                        break
        elif "usevulkan" in mydict and mydict['usevulkan'] is not None:
            if "noavx2" in mydict and mydict["noavx2"]:
                if vulkan_noavx2_option is not None:
                    runopts_var.set(vulkan_noavx2_option)
                    gpu_choice_var.set("All")
                    for opt in range(0,4):
                        if opt in mydict["usevulkan"]:
                            gpu_choice_var.set(str(opt))
                            break
            elif "failsafe" in mydict and mydict["failsafe"]:
                if vulkan_failsafe_option is not None:
                    runopts_var.set(vulkan_failsafe_option)
                    gpu_choice_var.set("All")
                    for opt in range(0,4):
                        if opt in mydict["usevulkan"]:
                            gpu_choice_var.set(str(opt))
                            break
            else:
                if vulkan_option is not None:
                    runopts_var.set(vulkan_option)
                    gpu_choice_var.set("All")
                    for opt in range(0,4):
                        if opt in mydict["usevulkan"]:
                            gpu_choice_var.set(str(opt))
                            break

        elif ("failsafe" in mydict and mydict["failsafe"]):
            if failsafe_option is not None:
                runopts_var.set(failsafe_option)
        elif "noavx2" in mydict and mydict["noavx2"]:
            if noavx2_option is not None:
                runopts_var.set(noavx2_option)
        elif "usecpu" in mydict and mydict["usecpu"]:
            if default_option is not None:
                runopts_var.set(default_option)
        if "gpulayers" in mydict and mydict["gpulayers"]:
            gpulayers_var.set(mydict["gpulayers"])
        else:
            gpulayers_var.set("0")
        if "maingpu" in mydict:
            maingpu_var.set(mydict["maingpu"])
        else:
            maingpu_var.set("-1")
        if "tensor_split" in mydict and mydict["tensor_split"]:
            tssep = ','.join(map(str, mydict["tensor_split"]))
            tensor_split_str_vars.set(tssep)
        if "draftgpusplit" in mydict and mydict["draftgpusplit"]:
            tssep = ','.join(map(str, mydict["draftgpusplit"]))
            draftgpusplit_str_vars.set(tssep)
        if "blasthreads" in mydict and mydict["blasthreads"]:
            blas_threads_var.set(str(mydict["blasthreads"]))
        else:
            blas_threads_var.set("")
        if "device" in mydict and mydict["device"]:
            deviceoverride_var.set(str(mydict["device"]))
        else:
            deviceoverride_var.set("")
        if "contextsize" in mydict and mydict["contextsize"]:
            contextsize = str(mydict["contextsize"])
            if contextsize not in contextsize_text:
                contextsize_text.append(contextsize)
                contextsize_text.sort(key=int)
                for slider in (quick_context_slider, context_slider):
                    slider.configure(to=len(contextsize_text)-1, number_of_steps=len(contextsize_text)-1)
            context_var.set(contextsize_text.index(contextsize))
        if "overridenativecontext" in mydict and mydict["overridenativecontext"]>0:
            customrope_var.set(1)
            manualrope_var.set(0)
            customrope_nativectx.set(str(mydict["overridenativecontext"]))
        elif "ropeconfig" in mydict and mydict["ropeconfig"] and len(mydict["ropeconfig"])>1:
            customrope_nativectx.set(default_native_ctx)
            if mydict["ropeconfig"][0]>0:
                customrope_var.set(1)
                manualrope_var.set(1)
                customrope_scale.set(str(mydict["ropeconfig"][0]))
                customrope_base.set(str(mydict["ropeconfig"][1]))
            else:
                customrope_var.set(0)
                manualrope_var.set(0)
        else:
            customrope_nativectx.set(default_native_ctx)
            customrope_var.set(0)
            manualrope_var.set(0)
        if "moeexperts" in mydict and mydict["moeexperts"]:
            moeexperts_var.set(mydict["moeexperts"])
        if "moecpu" in mydict and mydict["moecpu"]:
            moecpu_var.set(mydict["moecpu"])
        lazy_mode_var.set(mydict.get("lazy_mode", "auto"))
        moe_cache_mib_var.set(str(mydict.get("moe_cache_mib", 0)))
        if "ffncpu" in mydict and mydict["ffncpu"]:
            ffncpu_var.set(mydict["ffncpu"])
        if "defaultgenamt" in mydict and mydict["defaultgenamt"]:
            defaultgenamt_var.set(mydict["defaultgenamt"])
        if "genlimit" in mydict and mydict["genlimit"]:
            genlimit_var.set(mydict["genlimit"])
        else:
            genlimit_var.set(str(0))
        nobostoken_var.set(mydict["nobostoken"] if ("nobostoken" in mydict) else 0)
        jinja_var.set(mydict["jinja"] if ("jinja" in mydict) else 0)
        jinja_think_var.set("default")
        think_effort_var.set("default")
        jinja_kwargs = (mydict["jinja_kwargs"] if ("jinja_kwargs" in mydict and mydict["jinja_kwargs"]) else "")
        if isinstance(jinja_kwargs, type({})):
            jinja_kwargs = json.dumps(jinja_kwargs)
        if "jinjathink" in mydict:
            jinja_kwargs = (json.loads(jinja_kwargs) if jinja_kwargs else {})
            if mydict["jinjathink"]=="true":
                jinja_kwargs["enable_thinking"] = True
            if mydict["jinjathink"]=="false":
                jinja_kwargs["enable_thinking"] = False
            jinja_kwargs = json.dumps(jinja_kwargs) if jinja_kwargs else ""
        jinja_kwargs_var.set(jinja_kwargs if jinja_kwargs else "")
        jinjatemplate_var.set(mydict["jinjatemplate"] if ("jinjatemplate" in mydict and mydict["jinjatemplate"]) else "")

        enableguidance_var.set(mydict["enableguidance"] if ("enableguidance" in mydict) else 0)
        if "overridekv" in mydict and mydict["overridekv"]:
            override_kv_var.set(mydict["overridekv"])
        if "overridetensors" in mydict and mydict["overridetensors"]:
            override_tensors_var.set(mydict["overridetensors"])

        if "batchsize" in mydict and mydict["batchsize"]:
            blas_size_var.set(batchsize_values.index(str(mydict["batchsize"])))
        if "ubatchsize" in mydict and mydict["ubatchsize"] is not None:
            ubatch_size_var.set(batchsize_values.index(str(mydict["ubatchsize"])))
        else:
            ubatch_size_var.set(0)

        autofit_var.set(1 if "autofit" in mydict and mydict["autofit"] else 0)
        model_var.set(mydict["model_param"] if ("model_param" in mydict and mydict["model_param"]) else "")

        if "autofitpadding" in mydict and mydict["autofitpadding"]:
            autofit_padding_var.set(mydict["autofitpadding"])
        else:
            autofit_padding_var.set(str(default_autofit_padding))

        lora_var.set("")
        if "lora" in mydict and mydict["lora"]:
            if len(mydict["lora"]) > 1:
                lora_var.set(mydict["lora"][0])
            else:
                lora_var.set(mydict["lora"][0])
        loramult_var.set(str(mydict["loramult"]) if ("loramult" in mydict and mydict["loramult"]) else "1.0")

        splitmode_var.set(mydict["splitmode"] if ("splitmode" in mydict and mydict["splitmode"] in splitmode_choices) else splitmode_choices[0])
        mmq_var.set(0 if "nommq" in mydict and mydict["nommq"] else 1)

        mmproj_var.set(mydict["mmproj"] if ("mmproj" in mydict and mydict["mmproj"]) else "")
        mmprojcpu_var.set(1 if ("mmprojcpu" in mydict and mydict["mmprojcpu"]) else 0)
        if "visionmaxres" in mydict and mydict["visionmaxres"]:
            visionmaxres_var.set(mydict["visionmaxres"])
        if "visionmintokens" in mydict and mydict["visionmintokens"]:
            vision_min_tokens_var.set(mydict["visionmintokens"])
        if "visionmaxtokens" in mydict and mydict["visionmaxtokens"]:
            vision_max_tokens_var.set(mydict["visionmaxtokens"])
        draftmodel_var.set(mydict["draftmodel"] if ("draftmodel" in mydict and mydict["draftmodel"]) else "")
        if "draftamount" in mydict:
            draftamount_var.set(mydict["draftamount"])
        if "draftgpulayers" in mydict:
            draftgpulayers_var.set(mydict["draftgpulayers"])
        usemtp_var.set(1 if "usemtp" in mydict and mydict["usemtp"] else 0)

        ssl_cert_var.set("")
        ssl_key_var.set("")
        if "ssl" in mydict and mydict["ssl"]:
            if len(mydict["ssl"]) == 2:
                ssl_cert_var.set(mydict["ssl"][0])
                ssl_key_var.set(mydict["ssl"][1])

        password_var.set(mydict["password"] if ("password" in mydict and mydict["password"]) else "")
        pls_obj = ""
        if ("preloadstory" in mydict and mydict["preloadstory"]):
            pls_obj = mydict["preloadstory"] if not isinstance(mydict["preloadstory"], dict) else json.dumps(mydict["preloadstory"])
        preloadstory_var.set(pls_obj)
        savedatafile_var.set(mydict["savedatafile"] if ("savedatafile" in mydict and mydict["savedatafile"]) else "")
        mcpfile_var.set(mydict["mcpfile"] if ("mcpfile" in mydict and mydict["mcpfile"]) else "")
        chatcompletionsadapter_var.set(mydict["chatcompletionsadapter"] if ("chatcompletionsadapter" in mydict and mydict["chatcompletionsadapter"]) else "")
        port_var.set(mydict["port_param"] if ("port_param" in mydict and mydict["port_param"]) else defaultport)
        host_var.set(mydict["host"] if ("host" in mydict and mydict["host"]) else "")
        queuelimit_var.set(mydict["queuelimit"] if "queuelimit" in mydict else queue_concurrent_limit)
        multiplayer_var.set(mydict["multiplayer"] if ("multiplayer" in mydict) else 0)
        websearch_var.set(mydict["websearch"] if ("websearch" in mydict) else 0)
        download_dir_var.set(mydict["downloaddir"] if ("downloaddir" in mydict and mydict["downloaddir"]) else "")
        parallel_requests_var.set(mydict["parallelrequests"] if ("parallelrequests" in mydict and mydict["parallelrequests"]>1) else 1)
        parallel_total_context_var.set(mydict["paralleltotalcontext"] if ("paralleltotalcontext" in mydict and mydict["paralleltotalcontext"]>0) else "")

        horde_name_var.set(mydict["hordemodelname"] if ("hordemodelname" in mydict and mydict["hordemodelname"]) else "koboldcpp")
        horde_context_var.set(mydict["hordemaxctx"] if ("hordemaxctx" in mydict and mydict["hordemaxctx"]) else maxhordectx)
        horde_gen_var.set(mydict["hordegenlen"] if ("hordegenlen" in mydict and mydict["hordegenlen"]) else maxhordelen)
        horde_apikey_var.set(mydict["hordekey"] if ("hordekey" in mydict and mydict["hordekey"]) else "")
        horde_workername_var.set(mydict["hordeworkername"] if ("hordeworkername" in mydict and mydict["hordeworkername"]) else "")
        usehorde_var.set(1 if ("hordekey" in mydict and mydict["hordekey"]) else 0)
        beavernet_apikey_var.set(mydict["beavernetkey"] if ("beavernetkey" in mydict and mydict["beavernetkey"]) else "")
        usebeavernet_var.set(1 if ("beavernetkey" in mydict and mydict["beavernetkey"]) else 0)
        maxrequestsize_var.set(mydict["maxrequestsize"] if ("maxrequestsize" in mydict and mydict["maxrequestsize"]) else 32)
        ratelimit_var.set(mydict["ratelimit"] if ("ratelimit" in mydict and mydict["ratelimit"]) else 0)
        reqtimeout_var.set(mydict["reqtimeout"] if ("reqtimeout" in mydict and mydict["reqtimeout"]) else 0)
        rpcmode_var.set(mydict["rpcmode"] if ("rpcmode" in mydict and mydict["rpcmode"]) else "disabled")
        rpc_host_var.set(mydict["rpchost"] if ("rpchost" in mydict and mydict["rpchost"]) else "0.0.0.0")
        rpc_port_var.set(mydict["rpcport"] if ("rpcport" in mydict and mydict["rpcport"]) else str(default_rpc_port))
        rpcendpoints_var.set(mydict["rpctargets"] if ("rpctargets" in mydict and mydict["rpctargets"]) else "")
        rpc_device_var.set(mydict["rpcdevice"] if ("rpcdevice" in mydict and mydict["rpcdevice"]) else "")
        rpc_cache_dir_var.set(mydict["rpccache"] if ("rpccache" in mydict and mydict["rpccache"]) else "")

        sd_model_var.set(mydict["sdmodel"] if ("sdmodel" in mydict and mydict["sdmodel"]) else "")
        sd_clamped_var.set(int(mydict["sdclamped"]) if ("sdclamped" in mydict and mydict["sdclamped"]) else 0)
        sd_clamped_soft_var.set(int(mydict["sdclampedsoft"]) if ("sdclampedsoft" in mydict and mydict["sdclampedsoft"]) else 0)
        sd_threads_var.set(str(mydict["sdthreads"]) if ("sdthreads" in mydict and mydict["sdthreads"]) else str(default_threads))
        sd_quant_var.set(sd_quant_choices[(mydict["sdquant"] if ("sdquant" in mydict and mydict["sdquant"]>=0 and mydict["sdquant"]<len(sd_quant_choices)) else 0)])
        sd_flash_attention_var.set(1 if ("sdflashattention" in mydict and mydict["sdflashattention"]) else 0)
        sd_offload_cpu_var.set(1 if ("sdoffloadcpu" in mydict and mydict["sdoffloadcpu"]) else 0)
        sd_vae_device_var.set(sd_get_device_name(sd_resolve_device(mydict.get("sdvaedevice"), default_sdvaedevice)))
        sd_clip_device_var.set(sd_get_device_name(sd_resolve_device(mydict.get("sdclipdevice"), default_sdclipdevice)))
        sd_convdirect_var.set(sd_convdirect_option(mydict.get("sdconvdirect")))
        sd_vae_var.set(mydict["sdvae"] if ("sdvae" in mydict and mydict["sdvae"]) else "")
        sd_audio_vae_var.set(mydict["sdaudiovae"] if ("sdaudiovae" in mydict and mydict["sdaudiovae"]) else "")
        sd_llm_var.set(mydict["sdllm"] if ("sdllm" in mydict and mydict["sdllm"]) else "")
        sd_clip1_var.set(mydict["sdclip1"] if ("sdclip1" in mydict and mydict["sdclip1"]) else "")
        sd_clip2_var.set(mydict["sdclip2"] if ("sdclip2" in mydict and mydict["sdclip2"]) else "")
        sd_photomaker_var.set(mydict["sdphotomaker"] if ("sdphotomaker" in mydict and mydict["sdphotomaker"]) else "")
        sd_upscaler_var.set(mydict["sdupscaler"] if ("sdupscaler" in mydict and mydict["sdupscaler"]) else "")
        sd_vaeauto_var.set(1 if ("sdvaeauto" in mydict and mydict["sdvaeauto"]) else 0)
        sd_tiled_vae_var.set(str(mydict["sdtiledvae"]) if "sdtiledvae" in mydict else str(default_vae_tile_threshold))
        sdl_sanitized = sanitize_lora_list(mydict.get('sdlora'))
        sd_lora_var.set("|".join(sdl_sanitized))
        sd_loramult_var.set(" ".join(f"{n:.3f}".rstrip('0').rstrip('.') for n in mydict.get("sdloramult", [])))
        sd_main_gpu_var.set(sd_get_device_name(sd_resolve_device(mydict.get("sdmaingpu"))))
        if sdl_sanitized and len(sdl_sanitized)==1 and os.path.isdir(sdl_sanitized[0]):
            sd_runtime_loras_var.set(1)
        else:
            sd_runtime_loras_var.set(0)
        sd_vram_limit_var.set(str(mydict["sdvramlimit"]) if ("sdvramlimit" in mydict and mydict["sdvramlimit"]) else "")

        gendefaults = get_reasoning_defaults(mydict)
        if isinstance(gendefaults, type({})):
            gendefaults = json.dumps(gendefaults)
        gen_defaults_var.set(gendefaults)
        gen_defaults_overwrite_var.set(1 if "gendefaultsoverwrite" in mydict and mydict["gendefaultsoverwrite"] else 0)

        whisper_model_var.set(mydict["transcribemodel"] if ("transcribemodel" in mydict and mydict["transcribemodel"]) else "")
        transcribe_aligner_var.set(mydict["transcribealigner"] if ("transcribealigner" in mydict and mydict["transcribealigner"]) else "")

        tts_threads_var.set(str(mydict["ttsthreads"]) if ("ttsthreads" in mydict and mydict["ttsthreads"]) else str(default_threads))
        tts_model_var.set(mydict["ttsmodel"] if ("ttsmodel" in mydict and mydict["ttsmodel"]) else "")
        wavtokenizer_var.set(mydict["ttswavtokenizer"] if ("ttswavtokenizer" in mydict and mydict["ttswavtokenizer"]) else "")
        ttsgpu_var.set(mydict["ttsgpu"] if ("ttsgpu" in mydict) else 0)
        ttsmaxlen_var.set(str(mydict["ttsmaxlen"]) if ("ttsmaxlen" in mydict and mydict["ttsmaxlen"]) else str(default_ttsmaxlen))
        tts_dir_var.set(mydict["ttsdir"] if ("ttsdir" in mydict and mydict["ttsdir"]) else "")

        musicllm_var.set(mydict["musicllm"] if ("musicllm" in mydict and mydict["musicllm"]) else "")
        musicembeddings_var.set(mydict["musicembeddings"] if ("musicembeddings" in mydict and mydict["musicembeddings"]) else "")
        musicdiffusion_var.set(mydict["musicdiffusion"] if ("musicdiffusion" in mydict and mydict["musicdiffusion"]) else "")
        musicvae_var.set(mydict["musicvae"] if ("musicvae" in mydict and mydict["musicvae"]) else "")
        musiclowvram_var.set(mydict["musiclowvram"] if ("musiclowvram" in mydict) else 0)

        embeddings_model_var.set(mydict["embeddingsmodel"] if ("embeddingsmodel" in mydict and mydict["embeddingsmodel"]) else "")
        embeddings_ctx_var.set(str(mydict["embeddingsmaxctx"]) if ("embeddingsmaxctx" in mydict and mydict["embeddingsmaxctx"]) else "")
        embeddings_gpu_var.set(mydict["embeddingsgpu"] if ("embeddingsgpu" in mydict) else 0)

        admin_var.set(mydict["admin"] if ("admin" in mydict) else 0)
        agent_var.set(mydict["agent"] if ("agent" in mydict) else 0)
        agent_load_var.set(mydict["agentload"] if ("agentload" in mydict and mydict["agentload"]) else "")
        router_mode_var.set(mydict["routermode"] if ("routermode" in mydict) else 0)
        autoswap_mode_var.set(mydict["autoswapmode"] if ("autoswapmode" in mydict) else 0)
        autoswap_threshold_var.set(mydict["autoswapthreshold"] if ("autoswapthreshold" in mydict) else default_autoswap_threshold)
        admin_dir_var.set(mydict["admindir"] if ("admindir" in mydict and mydict["admindir"]) else "")
        baseconfig_var.set(mydict["baseconfig"] if ("baseconfig" in mydict and mydict["baseconfig"]) else "")
        admin_password_var.set(mydict["adminpassword"] if ("adminpassword" in mydict and mydict["adminpassword"]) else "")
        admin_unload_timeout_var.set(mydict["adminunloadtimeout"] if ("adminunloadtimeout" in mydict and mydict["adminunloadtimeout"]) else 0)
        singleinstance_var.set(mydict["singleinstance"] if ("singleinstance" in mydict) else 0)

        importvars_in_progress = False
        gui_changed_modelfile()
        if "istemplate" in mydict and mydict["istemplate"]:
            auto_set_backend_gui(True)

    def save_config_gui():
        nonlocal kcpp_exporting_template
        kcpp_exporting_template = False
        export_vars()
        savdict = json.loads(json.dumps(args.__dict__,indent=2))
        for key in deprecated_keys:
            savdict.pop(key, None)  # avoids KeyError if missing
        savdict["istemplate"] = False
        file_type = [("KoboldCpp Settings", "*.kcpps")]
        filename = zentk_asksaveasfilename(filetypes=file_type, defaultextension=".kcpps",title="Save kcpps settings config file")
        if not filename:
            return
        save_config_dict(filename, savdict, False)
        pass

    def load_config_gui(): #this is used to populate the GUI with a config file, whereas load_config_cli simply overwrites cli args
        file_type = [("KoboldCpp Settings", "*.kcpps *.kcppt")]
        global runmode_untouched, zenity_permitted
        filename = zentk_askopenfilename(filetypes=file_type, defaultextension=".kcppt", initialdir=None, title="Select kcpps or kcppt settings config file")
        if not filename or filename=="":
            return
        if not os.path.exists(filename) or os.path.getsize(filename)<4 or os.path.getsize(filename)>50000000: #for sanity, check invaid kcpps
            print("The selected config file seems to be invalid.")
            if zenity_permitted:
                print("You can try using the legacy filepicker instead (in Extra).")
            return
        runmode_untouched = False
        try:
            config = read_config_file(filename)
        except (OSError, ValueError) as ex:
            show_gui_msgbox("Invalid Config", f"Could not load config '{filename}': {ex}")
            return
        import_vars(config)
        pass

    def display_help():
        popup = ctk.CTkToplevel(root)
        popup.title("Help Menu")
        popup.geometry("380x440")
        templatedchoice_var = ctk.StringVar(value="")
        templatecatbox_var = ctk.StringVar(value="Newbie Templates")
        POPULAR_TEMPLATE_LBL = "Popular Templates"
        NEWB_TEMPLATE_LBL = "Newbie Templates"
        POPULAR_TEMPLATE_REPO = "popular-templates"
        NEWB_TEMPLATE_REPO = "newbie-templates"
        newbdesc1 = newbdesc2 = None
        def display_hf():
            popup.destroy()
            model_searcher()
        def fetch_easy_templates(a,b,c):
            nonlocal templatechoicebox, templatecatbox, newbdesc1, newbdesc2
            noobmodels = []
            resp = None
            if templatecatbox_var.get() == POPULAR_TEMPLATE_LBL:
                resp = make_url_request(f"https://huggingface.co/api/models/koboldcpp/{POPULAR_TEMPLATE_REPO}", None, 'GET', {}, 10)
                newbdesc1.pack_forget()
                newbdesc2.pack_forget()
                commdesc.pack(pady=(10, 0))
                for m in resp["siblings"]:
                    entry = m["rfilename"]
                    if entry.endswith(".kcppt"):
                        noobmodels.append(entry[:-6])
            else:
                resp = make_url_request(f"https://huggingface.co/api/models/koboldcpp/{NEWB_TEMPLATE_REPO}", None, 'GET', {}, 10)
                newbdesc1.pack(pady=(10, 0))
                newbdesc2.pack(pady=(10, 0))
                commdesc.pack_forget()
                for m in resp["siblings"]:
                    entry = m["rfilename"]
                    if entry.endswith(".kcppt") and "LowSpec" in entry:
                        noobmodels.append(entry[:-6])
                for m in resp["siblings"]:
                    entry = m["rfilename"]
                    if entry.endswith(".kcppt") and "MidSpec" in entry:
                        noobmodels.append(entry[:-6])
                for m in resp["siblings"]:
                    entry = m["rfilename"]
                    if entry.endswith(".kcppt") and "HighSpec" in entry:
                        noobmodels.append(entry[:-6])
            templatechoicebox.configure(values=noobmodels)
            if len(noobmodels)>0:
                templatedchoice_var.set(noobmodels[0])
        def load_easy_template():
            nonlocal templatechoicebox, templatecatbox, newbdesc1, newbdesc2
            cat = templatecatbox.get()
            repo = (POPULAR_TEMPLATE_REPO if cat==POPULAR_TEMPLATE_LBL else NEWB_TEMPLATE_REPO)
            fname = f"https://huggingface.co/koboldcpp/{repo}/resolve/main/{templatedchoice_var.get()}.kcppt"
            data = make_url_request(fname,data=None,method="GET")
            if data is not None:
                import_vars(data)
            popup.destroy()
        ctk.CTkLabel(popup, text="Helpful Newbie Resources").pack(pady=(5, 0))
        ctk.CTkButton(popup, text="Read the Wiki", command=display_wiki).pack(pady=5)
        ctk.CTkButton(popup, text="Read Starter Guides", command=display_starter_guides).pack(pady=5)
        ctk.CTkButton(popup, text="Search Model on Hugginface", command=display_hf).pack(pady=5)
        ctk.CTkLabel(popup, text="Or, Pick an Easy Template for Newbies").pack(pady=(12, 0))
        templatecatbox = ctk.CTkComboBox(popup, values=[NEWB_TEMPLATE_LBL,POPULAR_TEMPLATE_LBL], width=280, variable=templatecatbox_var, state="readonly")
        templatecatbox.pack(pady=5)
        templatechoicebox = ctk.CTkComboBox(popup, values=[], width=280, variable=templatedchoice_var, state="readonly")
        templatechoicebox.pack(pady=5)
        ctk.CTkButton(popup, text="Load Template", command=load_easy_template).pack(pady=5)
        newbdesc1 = ctk.CTkLabel(popup, text="LowSpec = Recommend 6GB VRAM\nMidSpec = Recommend 12GB VRAM\nHighSpec = Recommend 24GB VRAM")
        newbdesc1.pack(pady=(10, 0))
        newbdesc2 = ctk.CTkLabel(popup, text="Quickly get started with basic templates.\nSelect your desired use case.")
        newbdesc2.pack(pady=(10, 0))
        commdesc = ctk.CTkLabel(popup, text="Templates here are subject to change from time to time.\n\nFound a broken template? Want to contribute one?\nVisit https://huggingface.co/koboldcpp/popular-templates/")
        commdesc.pack_forget()
        templatecatbox_var.trace_add("write", fetch_easy_templates)
        fetch_easy_templates(1,1,1)
        popup.transient(root)

    def display_help_models():
        LaunchWebbrowser("https://github.com/LostRuins/koboldcpp/wiki#what-models-does-koboldcpp-support-what-architectures-are-supported","Cannot launch help in browser.")
    def display_starter_guides():
        LaunchWebbrowser("https://github.com/LostRuins/koboldcpp/wiki#step-by-step-guides","Cannot launch help in browser.")
    def display_wiki():
        LaunchWebbrowser("https://github.com/LostRuins/koboldcpp/wiki#the-koboldcpp-faq-and-knowledgebase","Cannot launch help in browser.")
    def display_updates():
        LaunchWebbrowser("https://github.com/LostRuins/koboldcpp/releases/latest","Cannot launch updates in browser.")

    ctk.CTkButton(tabs , text = "Launch", fg_color="#2f8d3c", hover_color="#2faa3c", command = guilaunch, width=100, height = 35 ).grid(row=1,column=1, stick="se", padx=(25), pady=5)

    ctk.CTkButton(tabs , text = "Update", fg_color="#9900cc", hover_color="#aa11dd", command = display_updates, width=90, height = 35 ).grid(row=1,column=0, stick="sw", padx= 5, pady=5)
    ctk.CTkButton(tabs , text = "Save Config", fg_color="#084a66", hover_color="#085a88", command = save_config_gui, width=60, height = 35 ).grid(row=1,column=1, stick="sw", padx= 5, pady=5)
    ctk.CTkButton(tabs , text = "Load Config", fg_color="#084a66", hover_color="#085a88", command = load_config_gui, width=60, height = 35 ).grid(row=1,column=1, stick="sw", padx= (92), pady=5)
    ctk.CTkButton(tabs , text = "Get Help", fg_color="#992222", hover_color="#bb3333", command = display_help, width=70, height = 35 ).grid(row=1,column=1, stick="sw", padx= (180), pady=5)

    # start a thread that tries to get actual gpu names and layer counts
    gpuinfo_thread = threading.Thread(target=auto_set_backend_gui)
    gpuinfo_thread.start() #submit job in new thread so nothing is waiting

    if args.showgui:
        if isinstance(args, argparse.Namespace):
            mydict = vars(args)
            import_vars(mydict)

    # runs main loop until closed or launch clicked
    try:
        root.mainloop()
    except (KeyboardInterrupt,SystemExit):
        exitcounter = 999
        print("Exiting by user request.")
        sys.exit(0)


    if nextstate==0:
        exitcounter = 999
        print("Exiting by user request.")
        sys.exit(0)
    else:
        # processing vars
        kcpp_exporting_template = False
        export_vars()
        # Cancel pending callbacks before destroy deletes their Tcl commands.
        for after_id in root.tk.splitlist(root.tk.call("after", "info")):
            root.tk.call("after", "cancel", after_id)
        root.destroy()

        if not has_valid_model():
            exitcounter = 999
            print("")
            time.sleep(0.5)
            print("Error: No valid model files were selected. Cannot continue.", flush=True)
            time.sleep(2)
            sys.exit(2)

def show_gui_msgbox(title,message):
    print(title + ": " + message, flush=True)
    try:
        from tkinter import messagebox
        import tkinter as tk
        root2 = tk.Tk()
        root2.attributes("-alpha", 0)
        messagebox.showerror(title=title, message=message)
        root2.withdraw()
        root2.destroy()
    except Exception:
        pass

def show_gui_yesnobox(title,message,icon='error'):
    print(title + ": " + message, flush=True)
    try:
        from tkinter import messagebox
        import tkinter as tk
        root2 = tk.Tk()
        root2.attributes("-alpha", 0)
        result = messagebox.askquestion(title=title, message=message,icon=icon)
        root2.withdraw()
        root2.destroy()
        return result
    except Exception:
        return False
        pass

def print_with_time(txt):
    print(f"{datetime.now().strftime('[%H:%M:%S]')} " + txt, flush=True)

def make_url_request(url, data, method='POST', headers={}, timeout=600, error_info=None):
    #error_info, when given, receives the http status and the json body's return code of a refused request
    global nocertify
    try:
        request = None
        ssl_cert_dir = os.environ.get('SSL_CERT_DIR')
        if not ssl_cert_dir and not nocertify and os.name != 'nt':
            os.environ['SSL_CERT_DIR'] = '/etc/ssl/certs'
        if data is not None:
            json_payload = json.dumps(data).encode('utf-8')
            request = urllib.request.Request(url, data=json_payload, headers=headers, method=method)
            request.add_header('content-type', 'application/json')
        else:
            request = urllib.request.Request(url, headers=headers, method=method)
        response_data = ""
        with urllib.request.urlopen(request,timeout=timeout) as response:
            if error_info is not None:
                error_info["status"] = response.status
            content_type = response.headers.get('Content-Type', '')
            response_data = response.read()
            if 'audio/wav' in content_type:
                return response_data #raw binary
            elif not response_data:
                return True #successful response with no body, e.g. HTTP 204
            else:
                json_response = json.loads(response_data.decode('utf-8',"ignore"))
                return json_response
    except urllib.error.HTTPError as e:
        errmsg = ""
        if error_info is not None:
            error_info["status"] = e.code
        try:
            errmsg = e.read().decode('utf-8',"ignore")
            print_with_time(f"Error: {e} - {errmsg}")
        except Exception as e:
            print_with_time(f"Error: {e}")
        if error_info is not None:
            try:
                error_info["rc"] = json.loads(errmsg).get("rc")
            except Exception:
                pass
        return None
    except Exception as e:
        print_with_time(f"Error: {e} - {response_data}")
        return None


class _BeaverNetWebSocketClosed(Exception):
    def __init__(self, code=None, reason=""):
        super().__init__(reason)
        self.code = code
        self.reason = reason


_BEAVERNET_API_URL = "https://net.beaverai.org/v1"
_BEAVERNET_INITIAL_MAX_FRAME_SIZE = 2 * 1024 * 1024
_BEAVERNET_BODY_FRAME_OVERHEAD = 65  # One length byte and up to 64 request-id bytes.


class _BeaverNetWebSocket:
    """Small WebSocket client for the embedded BeaverNet worker."""

    def __init__(self, url, max_frame_size):
        target = urllib.parse.urlsplit(url)
        if target.scheme != "wss" or not target.hostname:
            raise ValueError("BeaverNet worker URL must use wss://")
        port = target.port or 443
        raw_socket = socket.create_connection((target.hostname, port), timeout=15)
        try:
            self.socket = ssl.create_default_context().wrap_socket(raw_socket, server_hostname=target.hostname)
        except Exception:
            raw_socket.close()
            raise
        self.socket.settimeout(45)
        self.send_lock = threading.Lock()
        self.buffer = bytearray()
        self.closed = False
        self.max_frame_size = max_frame_size

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        path = target.path or "/"
        if target.query:
            path += "?" + target.query
        host = target.netloc
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "Sec-WebSocket-Protocol: beavernet-agent.1\r\n\r\n"
        )
        self.socket.sendall(request.encode("ascii"))
        response = self._read_headers()
        lines = response.decode("iso-8859-1").split("\r\n")
        if not lines or " 101 " not in lines[0]:
            self.abort()
            raise ConnectionError(f"WebSocket upgrade failed: {lines[0] if lines else 'no response'}")
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                key, value = line.split(":", 1)
                headers[key.strip().lower()] = value.strip()
        expected = base64.b64encode(hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()).decode("ascii")
        if headers.get("sec-websocket-accept") != expected or headers.get("sec-websocket-protocol") != "beavernet-agent.1":
            self.abort()
            raise ConnectionError("BeaverNet returned an invalid WebSocket handshake")

    def _read_headers(self):
        while b"\r\n\r\n" not in self.buffer:
            chunk = self.socket.recv(4096)
            if not chunk:
                raise ConnectionError("Connection closed during WebSocket upgrade")
            self.buffer.extend(chunk)
            if len(self.buffer) > 32768:
                raise ConnectionError("WebSocket upgrade headers are too large")
        at = self.buffer.index(b"\r\n\r\n") + 4
        headers = bytes(self.buffer[:at])
        del self.buffer[:at]
        return headers

    def _recv_exact(self, amount):
        while len(self.buffer) < amount:
            chunk = self.socket.recv(max(4096, amount - len(self.buffer)))
            if not chunk:
                raise _BeaverNetWebSocketClosed()
            self.buffer.extend(chunk)
        data = bytes(self.buffer[:amount])
        del self.buffer[:amount]
        return data

    def _recv_frame(self):
        first, second = self._recv_exact(2)
        if first & 0x70:
            raise ConnectionError("Unsupported WebSocket extension data")
        final = bool(first & 0x80)
        opcode = first & 0x0f
        masked = bool(second & 0x80)
        length = second & 0x7f
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        if length > self.max_frame_size:
            raise ConnectionError("BeaverNet WebSocket frame is too large")
        mask = self._recv_exact(4) if masked else None
        payload = self._recv_exact(length)
        if mask:
            payload = bytes(value ^ mask[index & 3] for index, value in enumerate(payload))
        return final, opcode, payload

    def recv_message(self):
        message_opcode = None
        chunks = []
        while True:
            final, opcode, payload = self._recv_frame()
            if opcode == 0x8:
                code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else None
                reason = payload[2:].decode("utf-8", "replace") if len(payload) > 2 else ""
                try:
                    self.send_frame(0x8, payload[:125])
                except Exception:
                    pass
                raise _BeaverNetWebSocketClosed(code, reason)
            if opcode == 0x9:
                self.send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode in (0x1, 0x2):
                if message_opcode is not None:
                    raise ConnectionError("Unexpected WebSocket data frame")
                message_opcode = opcode
                chunks = [payload]
            elif opcode == 0x0:
                if message_opcode is None:
                    raise ConnectionError("Unexpected WebSocket continuation frame")
                chunks.append(payload)
            else:
                raise ConnectionError("Unsupported WebSocket frame")
            if final:
                return message_opcode, b"".join(chunks)

    def send_frame(self, opcode, payload=b""):
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        mask = os.urandom(4)
        length = len(payload)
        if length < 126:
            header = bytes((0x80 | opcode, 0x80 | length))
        elif length <= 0xffff:
            header = bytes((0x80 | opcode, 0x80 | 126)) + struct.pack("!H", length)
        else:
            header = bytes((0x80 | opcode, 0x80 | 127)) + struct.pack("!Q", length)
        masked = bytes(value ^ mask[index & 3] for index, value in enumerate(payload))
        with self.send_lock:
            if self.closed:
                raise _BeaverNetWebSocketClosed()
            self.socket.sendall(header + mask + masked)

    def send_json(self, message):
        self.send_frame(0x1, json.dumps(message, separators=(",", ":")))

    def close(self, code=1000, reason=""):
        try:
            self.send_frame(0x8, struct.pack("!H", code) + reason.encode("utf-8")[:123])
        except Exception:
            pass
        self.abort()

    def abort(self):
        with self.send_lock:
            if self.closed:
                return
            self.closed = True
            try:
                self.socket.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            self.socket.close()


def _beavernet_api_request(api_key, method, path, data=None, timeout=30):
    """Call the BeaverNet provider API with its common URL and authorization."""
    error_info = {}
    result = make_url_request(
        _BEAVERNET_API_URL + path,
        data,
        method,
        {"Authorization": "Bearer " + api_key},
        timeout,
        error_info,
    )
    return error_info.get("status"), result


def _beavernet_error_message(result):
    if isinstance(result, dict):
        error = result.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str):
            return error
        if result.get("message"):
            return str(result["message"])
    return "unknown error"


def _reconcile_beavernet_model(api_key, upstream_id, model_name, max_concurrency):
    """Make an embedded-worker upstream contain exactly the loaded KoboldCpp model."""
    quoted_upstream = urllib.parse.quote(upstream_id, safe="")
    status, upstream = _beavernet_api_request(api_key, "GET", f"/upstreams/{quoted_upstream}")
    if status != 200 or not isinstance(upstream, dict):
        print_with_time(f"BeaverNet Worker - Could not read upstream models ({status}): {_beavernet_error_message(upstream)}")
        return False

    models = upstream.get("models") if isinstance(upstream.get("models"), list) else []
    current_model = None
    for model in models:
        if not isinstance(model, dict):
            continue
        if model.get("model") == model_name:
            current_model = model
            continue
        model_id = model.get("id")
        if not model_id:
            continue
        quoted_model = urllib.parse.quote(str(model_id), safe="")
        delete_status, delete_result = _beavernet_api_request(api_key, "DELETE", f"/upstreams/{quoted_upstream}/models/{quoted_model}")
        if delete_status not in (200, 204, 404):
            print_with_time(f"BeaverNet Worker - Could not remove stale model '{model.get('model')}' ({delete_status}): {_beavernet_error_message(delete_result)}")
            return False
        print_with_time(f"BeaverNet Worker - Removed stale model '{model.get('model')}'.")

    if current_model is None:
        add_status, add_result = _beavernet_api_request(
            api_key,
            "POST",
            f"/upstreams/{quoted_upstream}/models",
            {"model": model_name, "listed": True, "max_concurrency": max_concurrency},
            timeout=120,
        )
        if add_status not in (200, 201):
            print_with_time(f"BeaverNet Worker - Could not register model '{model_name}' ({add_status}): {_beavernet_error_message(add_result)}")
            return False
        print_with_time(f"BeaverNet Worker - Registered model '{model_name}'.")
    elif not current_model.get("listed") or current_model.get("paused"):
        model_id = current_model.get("id")
        if not model_id:
            print_with_time(f"BeaverNet Worker - Existing model '{model_name}' has no model id.")
            return False
        quoted_model = urllib.parse.quote(str(model_id), safe="")
        patch_status, patch_result = _beavernet_api_request(
            api_key,
            "PATCH",
            f"/upstreams/{quoted_upstream}/models/{quoted_model}",
            {"listed": True, "paused": False},
        )
        if patch_status != 200:
            print_with_time(f"BeaverNet Worker - Could not enable model '{model_name}' ({patch_status}): {_beavernet_error_message(patch_result)}")
            return False
        print_with_time(f"BeaverNet Worker - Enabled model '{model_name}'.")
    else:
        print_with_time(f"BeaverNet Worker - Model '{model_name}' is already registered.")

    if current_model is not None:
        model_id = current_model.get("id")
        if not model_id:
            print_with_time(f"BeaverNet Worker - Existing model '{model_name}' has no model id.")
            return False
        shared_limits = (((current_model.get("rateLimits") or {}).get("shared") or {}).get("own") or {})
        if shared_limits.get("maxConcurrency") != max_concurrency:
            rate_limits = {"max_concurrency": max_concurrency}
            for api_name, response_name in (
                ("per_minute", "perMinute"),
                ("per_hour", "perHour"),
                ("per_day", "perDay"),
            ):
                if shared_limits.get(response_name) is not None:
                    rate_limits[api_name] = shared_limits[response_name]
            quoted_model = urllib.parse.quote(str(model_id), safe="")
            limit_status, limit_result = _beavernet_api_request(
                api_key,
                "PUT",
                f"/upstreams/{quoted_upstream}/models/{quoted_model}/rate-limits/shared",
                rate_limits,
            )
            if limit_status not in (200, 204):
                print_with_time(f"BeaverNet Worker - Could not set model concurrency to {max_concurrency} ({limit_status}): {_beavernet_error_message(limit_result)}")
                return False
            print_with_time(f"BeaverNet Worker - Set model concurrency to {max_concurrency}.")

    probe_status, probe_result = _beavernet_api_request(api_key, "POST", f"/upstreams/{quoted_upstream}/probe", {}, timeout=60)
    if probe_status != 200:
        print_with_time(f"BeaverNet Worker - Model registered, but refresh probe failed ({probe_status}): {_beavernet_error_message(probe_result)}")
    return True


def _beavernet_device_id(local_url):
    machine = None
    for filename in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            with open(filename, encoding="utf-8") as file:
                machine = file.read().strip()
            if machine:
                break
        except OSError:
            pass
    if not machine and sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as key:
                machine = winreg.QueryValueEx(key, "MachineGuid")[0]
        except OSError:
            pass
    if not machine:
        machine = platform.node() or "koboldcpp"
    return hashlib.sha256(f"{machine}\n{local_url}".encode("utf-8")).hexdigest()


class _BeaverNetLocalCall:
    def __init__(self, websocket, local_url, method, path, headers, body, request_id, finished):
        self.websocket = websocket
        self.local = urllib.parse.urlsplit(local_url)
        self.method = method
        self.path = path
        self.headers = headers
        self.body = body
        self.request_id = request_id
        self.finished = finished
        self.cancelled = False
        self.connection = None

    def cancel(self):
        self.cancelled = True
        connection = self.connection
        if connection and connection.sock:
            try:
                connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _send_error(self, kind, message):
        if not self.cancelled:
            self.websocket.send_json({"t": "error", "id": self.request_id, "kind": kind, "message": str(message)[:300]})

    def run(self):
        global password
        completed = False
        connection_type = http.client.HTTPSConnection if self.local.scheme == "https" else http.client.HTTPConnection
        try:
            self.connection = connection_type(self.local.hostname, self.local.port, timeout=10)
            try:
                self.connection.connect()
            except OSError as error:
                self._send_error("connect", f"Can't reach local KoboldCpp: {error}")
                return
            self.connection.sock.settimeout(None)
            request_headers = {key: value for key, value in self.headers.items() if key in ("content-type", "accept", "x-beavernet-hop")}
            request_headers["x-koboldcpp-background-worker"] = "beavernet"
            if password:
                request_headers["authorization"] = "Bearer " + password
            self.connection.request(self.method, self.path, body=self.body or None, headers=request_headers)
            response = self.connection.getresponse()
            content_type = response.getheader("content-type")
            response_headers = {"content-type": content_type} if content_type else {}
            if self.cancelled:
                return
            self.websocket.send_json({"t": "head", "id": self.request_id, "status": response.status, "headers": response_headers})
            read = getattr(response, "read1", None) or response.read
            prefix = bytes((len(self.request_id),)) + self.request_id.encode("ascii")
            while not self.cancelled:
                chunk = read(64 * 1024)
                if not chunk:
                    break
                self.websocket.send_frame(0x2, prefix + chunk)
            if not self.cancelled:
                self.websocket.send_json({"t": "end", "id": self.request_id})
                completed = True
        except Exception as error:
            try:
                self._send_error("local", f"Local KoboldCpp request failed: {error}")
            except Exception:
                pass
        finally:
            if self.connection:
                try:
                    self.connection.close()
                except Exception:
                    pass
            self.finished(self.request_id, self.method, self.path, completed)


def run_beavernet_worker(args, api_key, worker_slots=None):
    """Minimal dependency-free BeaverNet agent for this KoboldCpp server."""
    global exitcounter, friendlymodelname
    server_url = _BEAVERNET_API_URL.replace("https://", "wss://", 1) + "/agent"
    local_url = get_my_epurl()
    local_size_limit = max(1, int(args.maxrequestsize or 32)) * 1024 * 1024
    allowed_paths = {
        "POST /v1/chat/completions",
        "POST /v1/completions",
        "POST /api/extra/tokencount",
        "GET /v1/models",
        "GET /api/extra/version",
        "GET /api/extra/true_max_context_length",
        "GET /props",
    }
    # determined upstream always for this api key. idea is that we'll reuse the same upstream for automated kcpp workers for this user.
    # ofc they can always add their own upstream if they use drummer's standalone agent, but this prevents kcpp from accidentally messing with other upstreams
    device_id = hashlib.sha256(f"kcpp_auto_upstream_for_{api_key}_{_beavernet_device_id(local_url)}".encode("utf-8")).hexdigest()
    stop_codes = {4001, 4003, 4004, 4006, 4009}
    if worker_slots is None:
        worker_slots = getattr(args, "parallelrequests", 1)
    max_inflight = max(1, min(64, int(worker_slots or 1)))
    retry_delay = 1
    announced_upstream = None
    registration_lock = threading.Lock()
    registered_model = [None]

    def register_when_ready(upstream_id, model_name, models_ready, session_closed):
        for _ in range(60):
            if models_ready.wait(1):
                break
            if session_closed.is_set() or exitcounter >= 100:
                return
        else:
            print_with_time("BeaverNet Worker - Initial model health check did not finish; automatic registration skipped.")
            return
        with registration_lock:
            registration = (upstream_id, model_name, max_inflight)
            if registered_model[0] == registration or session_closed.is_set() or exitcounter >= 100:
                return
            if _reconcile_beavernet_model(api_key, upstream_id, model_name, max_inflight):
                registered_model[0] = registration

    print(f"\n===\nEmbedded BeaverNet Worker Starting with {max_inflight} parallel request(s)...\n")
    # Best-effort provider resume on boot; do not block startup or repeat on reconnect.
    threading.Thread(
        target=_beavernet_api_request,
        args=(api_key, "PATCH", "/provider", {"status": "active"}),
        daemon=True,
    ).start()
    while exitcounter < 100:
        websocket = None
        max_body_size = local_size_limit
        calls = {}
        calls_lock = threading.Lock()
        pending = {}
        draining = [False]
        welcomed = False
        models_ready = threading.Event()
        session_closed = threading.Event()

        def call_finished(request_id, method, path, completed):
            with calls_lock:
                calls.pop(request_id, None)
                idle = not calls and not pending
            if completed and method == "GET" and path == "/v1/models":
                models_ready.set()
            if draining[0] and idle:
                websocket.close(1001, "Drained")

        try:
            # Keep the conservative legacy ceiling until the server advertises its
            # protocol limits. Request-body and WebSocket-frame limits are distinct.
            websocket = _BeaverNetWebSocket(server_url, _BEAVERNET_INITIAL_MAX_FRAME_SIZE)
            websocket.send_json({
                "t": "hello",
                "key": api_key,
                "upstream": None,
                "new": False,
                "device": device_id,
                "agent": {"name": "koboldcpp_embedded_worker", "version": KcppVersion},
                "paths": sorted(allowed_paths),
                "features": [],
                "max_inflight": max_inflight,
            })

            while exitcounter < 100:
                opcode, payload = websocket.recv_message()
                if opcode == 0x2:
                    if len(payload) < 2 or payload[0] == 0 or payload[0] > 64 or len(payload) < payload[0] + 1:
                        websocket.close(4008, "Bad body frame")
                        break
                    id_length = payload[0]
                    try:
                        request_id = payload[1:1 + id_length].decode("ascii")
                    except UnicodeDecodeError:
                        websocket.close(4008, "Bad request id")
                        break
                    if request_id in pending:
                        if not pending[request_id][2]:
                            pending[request_id][1].extend(payload[1 + id_length:])
                            if len(pending[request_id][1]) > max_body_size:
                                pending[request_id][1].clear()
                                pending[request_id][2] = True
                    continue

                try:
                    message = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    websocket.close(4008, "Bad JSON")
                    break
                if not isinstance(message, dict) or not isinstance(message.get("t"), str):
                    websocket.close(4008, "Bad control message")
                    break
                message_type = message["t"]

                if message_type == "welcome":
                    welcomed = True
                    retry_delay = 1
                    limits = message.get("limits") if isinstance(message.get("limits"), dict) else {}
                    if isinstance(limits.get("max_in"), int) and limits["max_in"] > 0:
                        max_body_size = min(local_size_limit, limits["max_in"])
                    if isinstance(limits.get("max_frame"), int) and limits["max_frame"] > 0:
                        local_frame_limit = local_size_limit + _BEAVERNET_BODY_FRAME_OVERHEAD
                        websocket.max_frame_size = min(local_frame_limit, limits["max_frame"])
                    upstream = message.get("upstream") if isinstance(message.get("upstream"), dict) else {}
                    upstream_id = upstream.get("id")
                    upstream_name = upstream.get("label") or upstream.get("name") or upstream_id or "unknown"
                    if announced_upstream != upstream_id:
                        action = "Created upstream" if message.get("created") else "Connected as"
                        print_with_time(f"BeaverNet Worker - {action} {upstream_name} ({upstream_id}).")
                        announced_upstream = upstream_id
                    else:
                        print_with_time("BeaverNet Worker - Reconnected.")
                    if isinstance(upstream_id, str) and upstream_id:
                        model_name = textName if autoswapmode and textName is not None else friendlymodelname
                        threading.Thread(
                            target=register_when_ready,
                            args=(upstream_id, model_name, models_ready, session_closed),
                            daemon=True,
                        ).start()
                elif message_type == "request":
                    request_id = message.get("id")
                    if isinstance(request_id, str) and 1 <= len(request_id) <= 64:
                        try:
                            request_id.encode("ascii")
                        except UnicodeEncodeError:
                            websocket.close(4008, "Bad request id")
                            break
                        else:
                            pending[request_id] = [message, bytearray(), False]
                elif message_type == "body_end":
                    request_id = message.get("id")
                    request_data = pending.pop(request_id, None)
                    if request_data is None:
                        continue
                    request, body, too_large = request_data
                    method = request.get("method")
                    path = request.get("path")
                    route = f"{method} {path}"
                    if too_large or route not in allowed_paths:
                        reason = "Request body is too large" if too_large else f"Not allowed: {route}"
                        websocket.send_json({"t": "error", "id": request_id, "kind": "refused", "message": reason})
                        continue
                    headers = request.get("headers") if isinstance(request.get("headers"), dict) else {}
                    headers = {str(key).lower(): str(value) for key, value in headers.items()}
                    with calls_lock:
                        if len(calls) >= max_inflight or request_id in calls:
                            call = None
                        else:
                            call = _BeaverNetLocalCall(websocket, local_url, method, path, headers, bytes(body), request_id, call_finished)
                            calls[request_id] = call
                    if call is None:
                        websocket.send_json({"t": "error", "id": request_id, "kind": "refused", "message": "Worker is busy"})
                    else:
                        threading.Thread(target=call.run, daemon=True).start()
                elif message_type == "cancel":
                    request_id = message.get("id")
                    pending.pop(request_id, None)
                    with calls_lock:
                        call = calls.get(request_id)
                    if call:
                        call.cancel()
                elif message_type == "drain":
                    draining[0] = True
                    with calls_lock:
                        idle = not calls and not pending
                    if idle:
                        websocket.close(1001, "Drained")
                        break

        except _BeaverNetWebSocketClosed as closed:
            if exitcounter >= 100:
                break
            if closed.code in stop_codes:
                hints = {
                    4001: "The BeaverNet API key was rejected.",
                    4003: "The BeaverNet upstream is unavailable.",
                    4004: "The BeaverNet account has reached its upstream limit.",
                    4006: "This BeaverNet upstream is connected from another machine.",
                    4009: "This BeaverNet agent protocol version is no longer supported.",
                }
                print_with_time(f"BeaverNet Worker stopped: {hints[closed.code]}")
                return
            if closed.code == 1001:
                retry_delay = 1
            elif welcomed:
                print_with_time(f"BeaverNet Worker disconnected{f' ({closed.code})' if closed.code else ''}; reconnecting in {retry_delay}s.")
        except Exception as error:
            if exitcounter < 100:
                print_with_time(f"BeaverNet Worker connection failed: {error}. Retrying in {retry_delay}s.")
        finally:
            session_closed.set()
            with calls_lock:
                active_calls = list(calls.values())
            for call in active_calls:
                call.cancel()
            if websocket:
                websocket.abort()

        if exitcounter >= 100:
            break
        for _ in range(retry_delay):
            if exitcounter >= 100:
                break
            time.sleep(1)
        retry_delay = min(retry_delay * 2, 30)

    print_with_time("BeaverNet Worker Shutdown - Server Closing.")

#A very simple and stripped down embedded horde worker with no dependencies
def run_horde_worker(args, api_key, worker_name, worker_id, parallel_batching_threads):
    global friendlymodelname, maxhordectx, maxhordelen, exitcounter, punishcounter, modelbusy, session_starttime, sslvalid
    epurl = get_my_epurl()

    def submit_completed_generation(url, jobid, sessionstart, submit_dict):
        global exitcounter, punishcounter, session_kudos_earned, session_jobs, rewardcounter
        error_info = {}
        reply = make_url_request_horde(url, submit_dict, error_info=error_info)
        if not reply and "message" in submit_dict and error_info.get("rc") in ("ChatSubmitInvalid", "ChatSubmitNonconformant", "ChatModelMismatch"):
            # A refused chat reply still needs to release its job.
            reply = make_url_request_horde(url, {"id": jobid, "model_id": friendlymodelname, "state": "faulted", "fault_reason": "reply_refused"})
        if not reply:
            punishcounter += 1
            print_with_time(f"Worker {worker_id} - Error, Job submit failed.")
        else:
            reward = reply["reward"]
            session_kudos_earned += reward
            session_jobs += 1
            curtime = datetime.now()
            elapsedtime = curtime - sessionstart
            hrs_float = elapsedtime.total_seconds() / 3600
            hrs = int(hrs_float)
            mins = elapsedtime.seconds // 60 % 60
            secs = elapsedtime.seconds % 60
            elapsedtimestr = f"{hrs:03d}h:{mins:02d}m:{secs:02d}s"
            earnrate = session_kudos_earned / hrs_float
            jobrate = session_jobs / hrs_float
            jobcost = session_kudos_earned / session_jobs
            print_with_time(f'Worker {worker_id} - Submitted {jobid} and earned {reward:.0f} kudos\n[Total:{session_kudos_earned:.0f} kudos, Time:{elapsedtimestr}, Jobs:{session_jobs}, EarnRate:{earnrate:.2f} kudos/hr, JobRate:{jobrate:.2f} jobs/hr, JobCost:{jobcost:.2f} kudos/job]')
            rewardcounter += 1
            if rewardcounter > 50:
                rewardcounter = 0
                if exitcounter > 1:
                    exitcounter -= 1

    def horde_headers(addmykey=False):
        global password
        headers = {"apikey": api_key,'User-Agent':'KoboldCppEmbeddedWorkerV2','Client-Agent':'KoboldCppEmbedWorker:2'}
        if addmykey and password!="":
            headers["Authorization"] = f"Bearer {password}"
        return headers

    def make_url_request_horde(url, data, method='POST',addmykey=False,error_info=None):
        ret = make_url_request(url, data, method, horde_headers(addmykey),
            timeout=args.reqtimeout, error_info=error_info)
        if not ret:
            print(f"Worker {worker_id} - Make sure your Horde API key and worker name is valid!")
        return ret

    def horde_chat_job(genurl, payload, jobid):
        # Return a submit body, or None when Horde has already settled a cancelled job.
        submit = {"id": jobid, "model_id": friendlymodelname, "state": "faulted"}
        try:
            messages_url = payload.pop("messages_url", None)
            if messages_url:
                with urllib.request.urlopen(messages_url, timeout=10) as response:
                    source = gzip.GzipFile(fileobj=response) if response.headers.get('Content-Encoding', '').lower() == 'gzip' else response
                    body = source.read(36 * 1024 * 1024 + 1)
                if len(body) > 36 * 1024 * 1024:
                    raise ValueError("messages exceed the 36 MiB limit")
                payload["messages"] = json.loads(body)
                if not isinstance(payload["messages"], list):
                    raise ValueError("messages_url did not contain a messages array")

            # Rough estimate of tokens to handle prompt_overflow_refused
            count_payload = {key: copy.deepcopy(payload[key]) for key in ("messages", "tools", "response_format") if key in payload}
            image_tokens = 0
            for message in count_payload.get("messages", []):
                if isinstance(message.get("content"), list):
                    for part in message["content"]:
                        if part.get("type") == "image_url":
                            part["image_url"] = {} # Base64 size is unrelated to the image's token cost.
                            image_tokens += 512
            count_text = json.dumps(count_payload, ensure_ascii=False)
            prompt_tokens = token_count_text(count_text, True)
            if prompt_tokens < 0:
                prompt_tokens = (len(count_text) + 2) // 3
            prompt_tokens += 32 + 16 * len(count_payload.get("messages", [])) + image_tokens
            output_tokens = int(payload.get("max_length", args.defaultgenamt))
            if prompt_tokens + output_tokens > maxctx:
                print_with_time(f"Worker {worker_id} - Chat job {jobid} estimated at {prompt_tokens} prompt + {output_tokens} output tokens exceeds configured context {maxctx}.")
                submit["fault_reason"] = "prompt_overflow"
                return submit

            # Use the same context budget for local generation as for the overflow check.
            payload["max_context_length"] = maxctx

            # Tool parsing needs the complete reply. Ordinary non-streamed jobs also use JSON.
            stream = payload.pop("stream_progress", False) is True and not payload.get("tools")
            payload["stream"] = stream
            if not stream:
                generation = make_url_request_horde(genurl, payload, addmykey=True)
            else:
                payload["stream_options"] = {"include_usage": True}
                message = {"role": "assistant", "content": "", "reasoning_content": ""}
                generation = None
                done = threading.Event()

                def read_stream():
                    nonlocal generation
                    try:
                        request = urllib.request.Request(genurl, data=json.dumps(payload).encode('utf-8'), headers=horde_headers(True))
                        request.add_header('Content-Type', 'application/json')
                        with urllib.request.urlopen(request, timeout=args.reqtimeout) as response:
                            if 'text/event-stream' not in response.headers.get('Content-Type', ''):
                                generation = json.loads(response.read())
                                return
                            finish_reason, usage = None, {}
                            for line in response:
                                if not line.startswith(b'data:'):
                                    continue # Local chat SSE emits one JSON data line per event, plus keepalives.
                                data = line[5:].strip()
                                if data == b'[DONE]':
                                    if finish_reason is not None:
                                        generation = {"choices": [{"message": message, "finish_reason": finish_reason}], "usage": usage}
                                        return
                                    break
                                event = json.loads(data)
                                if event.get("error"):
                                    raise ValueError(event["error"])
                                usage = event.get("usage") or usage
                                for choice in event.get("choices", []):
                                    delta = choice.get("delta") or {}
                                    if delta.get("tool_calls"):
                                        raise ValueError("unexpected tool call in a text stream")
                                    for key in ("content", "reasoning_content"):
                                        message[key] += delta.get(key) or ""
                                    finish_reason = choice.get("finish_reason") or finish_reason
                            raise ValueError("chat stream ended before a completed reply")
                    except Exception as e:
                        print_with_time(f"Worker {worker_id} - Chat stream failed: {e}")
                    finally:
                        done.set()

                reader = threading.Thread(target=read_stream, daemon=True)
                reader.start()
                offsets = {"content": 0, "reasoning_content": 0}
                seq, cancelled = 1, False
                try:
                    while True:
                        finished = done.wait(1)
                        if finished and not generation:
                            break
                        # Strings are replaced by the reader; each slice is a stable prefix.
                        delta = {key: message[key][offset:offset + 65536] for key, offset in offsets.items()}
                        if not any(delta.values()):
                            if finished:
                                break
                            continue
                        progress = {"id": jobid, "seq": seq, "delta": delta}
                        for attempt in range(3):
                            error_info = {}
                            ack = make_url_request(f'{cluster}/api/v2/generate/text/progress', progress, headers=horde_headers(), timeout=10, error_info=error_info)
                            if ack is not None or error_info.get("status") in (400, 401, 403, 404, 409, 413):
                                break
                            if attempt < 2:
                                time.sleep(1) # Retry the identical seq and delta, including after a lost acknowledgement.
                        if not isinstance(ack, dict) or ack.get("accepted_seq") != seq:
                            print_with_time(f"Worker {worker_id} - Chat progress stopped; will submit the final reply.")
                            break
                        if ack.get("cancelled") is True:
                            cancelled = True
                            make_url_request(f'{epurl}/api/extra/abort', {"genkey": payload["genkey"]}, headers=horde_headers(True), timeout=10)
                            break
                        for key in offsets:
                            offsets[key] += len(delta[key])
                        seq += 1
                finally:
                    reader.join() # No progress posts may outlive this job's final submission.
                if cancelled:
                    print_with_time(f"Worker {worker_id} - Chat job {jobid} cancelled by Horde.")
                    return None

            if not generation or generation.get("error"):
                raise ValueError("backend did not return a chat completion")
            choice = generation["choices"][0]
            message = choice["message"]
            finish_reason = choice["finish_reason"]
            if finish_reason not in ("stop", "length", "tool_calls", "content_filter"):
                raise ValueError(f"invalid finish_reason: {finish_reason}")
            reply = {"role": "assistant", "content": message.get("content") or ""}
            for key in ("tool_calls", "reasoning_content"):
                if message.get(key):
                    reply[key] = message[key]
            for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
                value = (generation.get("usage") or {}).get(key)
                if value is not None:
                    submit[key] = value
            submit.update(message=reply, finish_reason=finish_reason, state="ok")
        except Exception as e:
            print_with_time(f"Worker {worker_id} - Chat job {jobid} failed: {e}")
        return submit

    current_id = None
    current_payload = None
    current_generation = None
    session_starttime = datetime.now()
    sleepy_counter = 0 #if this exceeds a value, worker becomes sleepy (slower)
    exitcounter = 0
    print(f"\n===\nEmbedded Horde Worker '{worker_name}' Starting...\n(To use your own Horde Bridge/Scribe worker instead, don't set your API key)\n")
    BRIDGE_AGENT = "KoboldCppEmbedWorker:2:https://github.com/LostRuins/koboldcpp"
    cluster = "https://aihorde.net"
    while exitcounter < 10:
        time.sleep(3)
        readygo = make_url_request_horde(f'{epurl}/api/v1/info/version', None,'GET',addmykey=True)
        if readygo:
            print_with_time(f"Worker {worker_id} - Embedded Horde Worker '{worker_name}' is started.")
            break

    while exitcounter < 10:
        currentjob_attempts = 0
        current_generation = None

        if punishcounter >= 5:
            punishcounter = 0
            exitcounter += 1
            if exitcounter < 10:
                penaltytime = (2 ** exitcounter)
                print_with_time(f"Horde Worker Paused for {penaltytime} min - Too many errors. It will resume automatically, but you should restart it.")
                print_with_time("Caution: Too many failed jobs may lead to entering maintenance mode.")
                time.sleep(60 * penaltytime)
                print_with_time(f"Worker {worker_id} - Horde Worker Resumed")
            else:
                 print_with_time(f"Worker {worker_id} - Horde Worker Exit limit reached, too many errors.")

        global last_non_horde_req_time
        sec_since_non_horde = time.time() - last_non_horde_req_time
        no_recent_local_usage = sec_since_non_horde>20
        if not no_recent_local_usage:
            #print_with_time(f"Recent Local Usage - Horde Worker Waiting...")
            time.sleep(1)
            continue

        #first, make sure we are not generating (queue is empty)
        if modelbusy.locked():
            time.sleep(0.2)
            continue

        #pop new request
        gen_dict = {
            "name": worker_name,
            "models": [friendlymodelname],
            "max_length": maxhordelen,
            "max_context_length": min(maxctx,(maxctx if maxhordectx==0 else maxhordectx)),
            "priority_usernames": [],
            "softprompts": [],
            "bridge_agent": BRIDGE_AGENT,
        }
        if parallel_batching_threads>1:
            gen_dict["threads"] = parallel_batching_threads

        horde_ctxlimit = min(maxctx, maxctx if maxhordectx == 0 else maxhordectx)
        horde_chat_limits = {
            "max_context_length": horde_ctxlimit,
            "max_length": maxhordelen,
            "tools_max_temperature": tools_max_temperature,
        }
        gen_dict["chat_jobs"] = True
        gen_dict["chat_features"] = ["seed", "presence_penalty", "tools", "json_object", "json_schema", "reasoning_effort"]
        gen_dict["image_transports"] = ["messages_url"]
        if has_vision_support:
            gen_dict["chat_features"].append("vision")
            gen_dict["image_transports"].append("base64")

        gen_dict["chat_features"].append("prompt_overflow_refused")
        gen_dict["chat_limits"] = dict(horde_chat_limits)
        gen_dict["model_id"] = friendlymodelname
        pop = make_url_request_horde(f'{cluster}/api/v2/generate/text/pop',gen_dict)
        if not pop:
            punishcounter += 1
            print_with_time(f"Worker {worker_id} - Failed to fetch job from {cluster}. Waiting 10 seconds...")
            time.sleep(10)
            continue
        if not pop["id"]:
            slp = (1 if sleepy_counter<10 else (2 if sleepy_counter<25 else 3))
            time.sleep(slp)
            sleepy_counter += 1
            if sleepy_counter==20:
                print_with_time(f"Worker {worker_id} - No recent jobs, entering low power mode...")
            continue

        sleepy_counter = 0
        current_id = pop['id']
        current_payload = pop['payload']
        is_chat_job = bool(pop.get('chat', False))
        print("") #empty newline
        print_with_time(f"Job {current_id} received from {cluster} for {current_payload.get('max_length',0)} tokens and {current_payload.get('max_context_length',0)} max context. Starting generation...")

        #do gen
        submit_dict = None
        while exitcounter < 10:
            if parallel_batching_threads>1 or not modelbusy.locked():
                #horde gets a genkey to avoid KCPP overlap
                current_payload['genkey'] = f"HORDEREQ_{current_id}" if is_chat_job else f"HORDEREQ_{random.randint(100, 999)}"
                genurl = f'{epurl}/v1/chat/completions' if is_chat_job else f'{epurl}/api/v1/generate'
                if is_chat_job:
                    current_payload['is_chat_job'] = True
                    submit_dict = horde_chat_job(genurl, current_payload, current_id)
                    break # A failed chat job is faulted, never regenerated after publishing partial text.
                current_generation = make_url_request_horde(genurl, current_payload, method='POST',addmykey=True)
                if current_generation:
                    break
                else:
                    currentjob_attempts += 1
                    if currentjob_attempts>5:
                        break

            print_with_time(f"Worker {worker_id} - Server Busy - Not ready to generate...")
            time.sleep(5)

        #submit reply
        print("") #empty newline
        if current_generation:
            submit_dict = {
                "id": current_id,
                "generation": current_generation["results"][0]["text"],
                "state": "ok"
            }
        elif not is_chat_job:
            print_with_time(f"Worker {worker_id} - Error, Abandoned current job due to errors. Getting new job.")
        if submit_dict is not None:
            submiturl = cluster + '/api/v2/generate/text/submit'
            submit_thread = threading.Thread(target=submit_completed_generation, args=(submiturl, current_id, session_starttime, submit_dict))
            submit_thread.start() #submit job in new thread so nothing is waiting
        current_id = None
        current_payload = None
        time.sleep(0.1)

    if exitcounter<100:
        print_with_time(f"Worker {worker_id} - Horde Worker Shutdown - Too many errors.")
    else:
        print_with_time(f"Worker {worker_id} - Horde Worker Shutdown - Server Closing.")
    exitcounter = 999
    time.sleep(3)
    sys.exit(2)

def convert_invalid_args(args):
    dict = args
    if isinstance(args, argparse.Namespace):
        dict = vars(args)
    if "usecuda" not in dict and "usecublas" in dict and dict["usecublas"]:
        dict["usecuda"] = dict["usecublas"]
    if "whispermodel" in dict and dict["whispermodel"] and not dict.get("transcribemodel"):
        dict["transcribemodel"] = dict["whispermodel"]
    if "usecuda" in dict and dict["usecuda"] and "lowvram" in dict["usecuda"]:
        dict["lowvram"] = True
    if "usecuda" in dict and dict["usecuda"] and "nommq" in dict["usecuda"]:
        dict["nommq"] = True
    if "usecuda" in dict and dict["usecuda"] and "rowsplit" in dict["usecuda"]:
        dict["splitmode"] = "row"
    if "batchsize" not in dict and "blasbatchsize" in dict and dict["blasbatchsize"]:
        dict["batchsize"] = dict["blasbatchsize"]
    if "sdconfig" in dict and dict["sdconfig"] and len(dict["sdconfig"])>0:
        dict["sdmodel"] = dict["sdconfig"][0]
        if dict["sdconfig"] and len(dict["sdconfig"]) > 1:
            dict["sdclamped"] = 512
        if dict["sdconfig"] and len(dict["sdconfig"]) > 2:
            dict["sdthreads"] = int(dict["sdconfig"][2])
        if dict["sdconfig"] and len(dict["sdconfig"]) > 3:
            dict["sdquant"] = (2 if dict["sdconfig"][3]=="quant" else 0)
    if "hordeconfig" in dict and dict["hordeconfig"] and dict["hordeconfig"][0]!="":
        dict["hordemodelname"] = dict["hordeconfig"][0]
        if len(dict["hordeconfig"]) > 1:
            dict["hordegenlen"] = int(dict["hordeconfig"][1])
        if len(dict["hordeconfig"]) > 2:
            dict["hordemaxctx"] = int(dict["hordeconfig"][2])
        if len(dict["hordeconfig"]) > 4:
            dict["hordekey"] = dict["hordeconfig"][3]
            dict["hordeworkername"] = dict["hordeconfig"][4]
    if "noblas" in dict and dict["noblas"]:
        dict["usecpu"] = True
    if "failsafe" in dict and dict["failsafe"]: #failsafe implies noavx2
        dict["noavx2"] = True
    if "skiplauncher" in dict and dict["skiplauncher"]:
        dict["showgui"] = False
    if ("model_param" not in dict or not dict["model_param"]) and ("model" in dict):
        model_value = dict["model"] #may be null, empty/non-empty string, empty/non empty array
        if isinstance(model_value, str) and model_value:  # Non-empty string
            dict["model_param"] = model_value
        elif isinstance(model_value, list) and model_value:  # Non-empty list
            dict["model_param"] = model_value[0]  # Take the first file in the list
    if ("port_param" in dict and dict["port_param"] and dict["port_param"]!=defaultport):
        dict["port"] = dict["port_param"]
    if "sdnotile" in dict and "sdtiledvae" not in dict:
        dict["sdtiledvae"] = (0 if (dict["sdnotile"]) else default_vae_tile_threshold) # convert legacy option
    if "sdt5xxl" in dict and dict["sdt5xxl"] and not dict.get("sdllm"):
        dict["sdllm"] = dict["sdt5xxl"] # convert legacy option
    if 'sdquant' in dict and type(dict['sdquant']) is bool:
        dict['sdquant'] = 2 if dict['sdquant'] else 0
    if "sdclipl" in dict and "sdclip1" not in dict:
        dict["sdclip1"] = dict["sdclipl"]
    if "sdclipg" in dict and "sdclip2" not in dict:
        dict["sdclip2"] = dict["sdclipg"]
    if "jinja_tools" in dict:
        if dict["jinja_tools"]:
            dict["jinja"] = True
        del dict["jinja_tools"]
    if "jinjathink" in dict and dict["jinjathink"] and dict["jinjathink"]!="default":
        dict["jinja"] = True
        jinja_kwargs = None
        if "jinja_kwargs" in dict and dict["jinja_kwargs"]:
            try:
                if isinstance(dict["jinja_kwargs"], str):
                    jinja_kwargs = json.loads(dict["jinja_kwargs"])
                elif isinstance(dict["jinja_kwargs"], type({})):
                    jinja_kwargs = dict["jinja_kwargs"]
            except Exception:
                jinja_kwargs = None
        else:
            jinja_kwargs = {}
        if isinstance(jinja_kwargs, type({})):
            jinja_kwargs["enable_thinking"] = dict["jinjathink"]=="true"
            dict["jinja_kwargs"] = json.dumps(jinja_kwargs)
    if "jinja_kwargs" in dict and dict["jinja_kwargs"]:
        dict["jinja"] = True
    if "sdgendefaults" in dict and "gendefaults" not in dict:
        dict["gendefaults"] = dict["sdgendefaults"]
    if "gendefaults" in dict and dict["gendefaults"]:
        # legacy: the gendefaults field for custom sigma list aliases was named
        # 'custom_sigmas', which collides with the flat sigma list accepted on the API
        gend = parse_json_object(dict["gendefaults"], "gendefaults", silent=True)
        if isinstance(gend, type({})) and isinstance(gend.get("custom_sigmas"), type({})) and "custom_sigma_aliases" not in gend:
            gend["custom_sigma_aliases"] = gend.pop("custom_sigmas")
            dict["gendefaults"] = json.dumps(gend)
    if "flashattention" in dict and "noflashattention" not in dict:
        dict["noflashattention"] = not dict["flashattention"]
    if "useswa" in dict and "noswa" not in dict:
        dict["noswa"] = not dict["useswa"]
    if "sdlora" in dict:
        dict["sdlora"] = sanitize_lora_list(dict["sdlora"])
    if "sdloramult" in dict:
        dict["sdloramult"] = sanitize_lora_multipliers(dict["sdloramult"])
    if "sdclipgpu" in dict and dict.get("sdclipdevice") is None:
        dict["sdclipdevice"] = sd_get_device_number("main" if dict["sdclipgpu"] else "CPU")
    if "sdvaecpu" in dict and dict.get("sdvaedevice") is None:
        dict["sdvaedevice"] = sd_get_device_number("CPU" if dict["sdvaecpu"] else "main")
    return args

def setuptunnel(global_memory, has_sd, has_music):
    # This script will help setup a cloudflared tunnel for accessing KoboldCpp over the internet
    # It should work out of the box on both linux and windows
    try:
        global sslvalid
        httpsaffix = ("https" if sslvalid else "http")
        tunnelbinary = None

        def run_tunnel():
            tunnelproc = None
            tunneloutput = ""
            tunnelrawlog = ""
            time.sleep(0.2)

            if os.name == 'nt':
                print("Starting Cloudflare Tunnel for Windows, please wait...", flush=True)
            elif sys.platform == "darwin":
                print("Starting Cloudflare Tunnel for MacOS, please wait...", flush=True)
            elif sys.platform == "linux" and platform.machine().lower() == "aarch64":
                print("Starting Cloudflare Tunnel for ARM64 Linux, please wait...", flush=True)
            else:
                print("Starting Cloudflare Tunnel for Linux, please wait...", flush=True)

            displayedport = (args.port if not args.proxy_port else args.proxy_port)
            tunnelcmd = [tunnelbinary, "tunnel", "--url", f"{httpsaffix}://localhost:{int(displayedport)}"]
            if sslvalid:
                tunnelcmd.append("--no-tls-verify")

            if sys.platform == "linux":
                clean_env = os.environ.copy()
                clean_env.pop("LD_LIBRARY_PATH", None)
                clean_env["PATH"] = "/usr/bin:/bin"
                tunnelproc = subprocess.Popen(tunnelcmd, text=True, encoding='utf-8', stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=clean_env)
            else:
                tunnelproc = subprocess.Popen(tunnelcmd, text=True, encoding='utf-8', stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            time.sleep(10)

            def tunnel_reader():
                nonlocal tunnelproc,tunneloutput,tunnelrawlog
                pattern = r'https://[\w\.-]+\.trycloudflare\.com'
                while True:
                    line = tunnelproc.stderr.readline() #cloudflare writes to stderr for some reason
                    tunnelrawlog += line+"\n"
                    if not line:
                        return
                    found = re.findall(pattern, line)
                    for x in found:
                        tunneloutput = x
                        if global_memory and global_memory["load_complete"]:
                            print(f"Your remote Kobold API can be found at {tunneloutput}/api")
                            print(f"Your remote OpenAI Compatible API can be found at {tunneloutput}/v1")
                            print(f"Your remote llama.cpp secondary WebUI at {tunneloutput}/lcpp/")
                            if has_sd:
                                print(f"StableUI is available at {tunneloutput}/sdui/")
                            if has_music:
                                print(f"MusicUI is available at {tunneloutput}/musicui/")
                            print("======\n")
                            print(f"Your remote tunnel is ready, please connect to {tunneloutput}", flush=True)
                        if global_memory:
                            global_memory["tunnel_url"] = tunneloutput
                        return

            tunnel_reader_thread = threading.Thread(target=tunnel_reader)
            tunnel_reader_thread.start()
            time.sleep(5)
            if tunneloutput=="":
                print(f"Error: Could not create cloudflare tunnel!\nMore Info:\n{tunnelrawlog}", flush=True)
            time.sleep(0.5)
            tunnelproc.wait()

        if os.name == 'nt':
            tunnelbinary = downloader_internal("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe", "cloudflared.exe", True, 500000)
        elif sys.platform == "darwin":
            if platform.machine().lower() in ("arm64", "aarch64"):
                archive = downloader_internal("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-arm64.tgz", "cloudflared-darwin-arm64.tgz", True, 500000)
            else:
                archive = downloader_internal("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-amd64.tgz", "cloudflared-darwin-amd64.tgz", True, 500000)
            if not archive:
                raise RuntimeError("Could not download cloudflared")
            tunnel_dir = os.path.dirname(os.path.abspath(archive))
            subprocess.run(["tar", "-xzf", archive, "-C", tunnel_dir], check=True)
            tunnelbinary = os.path.join(tunnel_dir, "cloudflared")
            subprocess.run(["chmod", "+x", tunnelbinary], check=True)
        elif sys.platform == "linux" and platform.machine().lower() == "aarch64":
            tunnelbinary = downloader_internal("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64", "cloudflared-linux-arm64", True, 500000)
            if tunnelbinary:
                subprocess.run(["chmod", "+x", tunnelbinary], check=True)
        else:
            tunnelbinary = downloader_internal("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "cloudflared-linux-amd64", True, 500000)
            if tunnelbinary:
                subprocess.run(["chmod", "+x", tunnelbinary], check=True)

        if not tunnelbinary:
            raise RuntimeError("Could not download cloudflared")

        tunnelbinary = os.path.abspath(tunnelbinary)
        print("Attempting to start tunnel thread...", flush=True)
        tunnel_thread = threading.Thread(target=run_tunnel)
        tunnel_thread.start()
    except Exception as ex:
        print("Remote Tunnel Failed!")
        print(str(ex))
        return None

def reload_from_new_args(newargs):
    try:
        args.istemplate = False
        newargs = convert_invalid_args(newargs)
        protected_args = ["remotetunnel","showgui","port","host","port_param","admin","adminpassword","password","adminunloadtimeout","routermode","admindir","ssl","nocertify","benchmark","prompt","config","baseconfig","downloaddir","rpcmode","rpchost","rpcport","rpcdevice","rpccache","allow_config_onready"]
        for key, value in newargs.items(): #do not overwrite certain values
            if key == "onready" and getattr(args, "allow_config_onready", False):
                setattr(args, key, value)
            elif key not in protected_args and key != "onready":
                setattr(args, key, value)
        setattr(args,"showgui",False)
        setattr(args,"benchmark",False)
        setattr(args,"prompt","")
        setattr(args,"config",None)
        setattr(args,"launch",None)
        if "istemplate" in newargs and newargs["istemplate"]:
            auto_set_backend_cli()
    except Exception as e:
        print(f"Reload New Config Failed: {e}")

def reload_new_config(filename,defaultargs,overwrite_blank=False): #for changing config after launch
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        try:
            config = json.load(f)
            for key, value in defaultargs.items():   # Fill missing defaults directly into config
                if key not in config:
                    config[key] = value
                elif overwrite_blank and key in config and config[key] in (None, ""):
                    config[key] = value
            reload_from_new_args(config)
        except Exception as e:
            print(f"Reload New Config Failed: {e}")

def read_config_file(filename):
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError("Config must contain a JSON object.")
    return config

def get_cli_arg_overrides(parser, argv=None):
    # Reuse argparse's alias/value handling, omitting arguments that were not supplied.
    explicit_parser = copy.deepcopy(parser)
    for action in explicit_parser._actions:
        action.default = None
    explicit = {key: value for key, value in vars(explicit_parser.parse_args(argv)).items() if value is not None}
    model = explicit.get("model_param", "")
    if model.lower().split("?")[0].endswith(('.kcpps', '.kcppt')):
        explicit.pop("model_param") # positional config files are not model overrides
    overrides = set(explicit)
    if overrides & {"model", "model_param"}:
        overrides.update(("model", "model_param"))
    if overrides & {"port", "port_param"}:
        overrides.update(("port", "port_param"))
    return overrides

def get_reasoning_defaults(config):
    defaults = config.get("gendefaults") or ""
    effort = config.get("reasoningeffort", "default")
    if effort and effort != "default":
        defaults = (parse_json_object(defaults, "gendefaults") or {}).copy()
        defaults["reasoning_effort"] = effort
        defaults = json.dumps(defaults)
    return defaults

def load_config_cli(filename):
    print(f"Loading configuration file {filename}...")
    try:
        config = read_config_file(filename)
    except (OSError, ValueError) as ex:
        exit_with_error(2, f"Could not load config '{filename}': {ex}")
        return
    config = convert_invalid_args(config)
    if "onready" in config and not getattr(args, "allow_config_onready", False):
        config["onready"] = "" #do not allow onready commands from config
    if "allow_config_onready" in config:
        del config["allow_config_onready"] #do not allow configs to opt into onready commands
    args.istemplate = False
    for key, value in config.items():
        if key in cli_arg_overrides:
            if key!="config":
                print(f"Overriding Config Value: {key}")
        else:
            setattr(args, key, value)
    if args.istemplate:
        print("\nA .kcppt template was selected from CLI...")
        if (args.usecuda is None) and (args.usevulkan is None):
            print("Automatically selecting your backend...")
            auto_set_backend_cli()

def apply_agent_launch_safeguards(launch_args):
    if not launch_args.agent:
        return

    if launch_args.cli:
        launch_args.host = "127.0.0.1"  # The same-terminal agent uses a local API.

    adjustments = []
    if launch_args.defaultgenamt < 10240:
        adjustments.append(f"default generation amount increased from {launch_args.defaultgenamt} to 10240")
        launch_args.defaultgenamt = 10240
    if launch_args.contextsize < 32768:
        adjustments.append(f"context size increased from {launch_args.contextsize} to 32768")
        launch_args.contextsize = 32768
    if not launch_args.jinja:
        adjustments.append("Jinja chat templates enabled")
        launch_args.jinja = True
    if adjustments:
        print("\nWARNING: KoboldCpp Agent adjusted launch settings for reliable tool use:")
        for adjustment in adjustments:
            print(f"  - {adjustment}")
        print()

def convert_args_to_template(savdict):
    savdict["istemplate"] = True
    savdict["gpulayers"] = -1
    savdict["threads"] = -1
    savdict["hordekey"] = ""
    savdict["hordeworkername"] = ""
    savdict["beavernetkey"] = ""
    savdict["sdthreads"] = 0
    savdict["maingpu"] = -1
    savdict["sdmaingpu"] = -1
    savdict["password"] = None
    savdict["adminpassword"] = None
    savdict["usemmap"] = False
    savdict["usemlock"] = False
    savdict["usedirectio"] = False
    savdict["debugmode"] = 0
    savdict["ssl"] = None
    savdict["usecuda"] = None
    savdict["usevulkan"] = None
    savdict["usecpu"] = None
    savdict["tensor_split"] = None
    savdict["draftgpusplit"] = None
    savdict["config"] = None
    savdict["ttsthreads"] = 0
    savdict["nommq"] = False
    savdict["splitmode"] = splitmode_choices[0]
    return savdict

def save_config_cli(filename, template):
    savdict = json.loads(json.dumps(args.__dict__))
    if template:
        savdict = convert_args_to_template(savdict)
    else:
        savdict["istemplate"] = False
    if filename is None:
        return
    filenamestr = save_config_dict(filename, savdict, template)
    print(f"\nSaved configuration file as {filenamestr}\nIt can be loaded with --config [filename] in future.")
    pass

def delete_old_pyinstaller():
    try:
        base_path = sys._MEIPASS
    except Exception:
        return # not running from pyinstaller
    if not base_path:
        return

    selfdirpath = os.path.abspath(base_path)
    temp_parentdir_path = os.path.abspath(os.path.join(base_path, '..'))
    for dirname in os.listdir(temp_parentdir_path):
        absdirpath = os.path.abspath(os.path.join(temp_parentdir_path, dirname))
        if os.path.isdir(absdirpath) and os.path.basename(absdirpath).startswith('_MEI'): #only delete kobold pyinstallers
            if absdirpath!=selfdirpath and (time.time() - os.path.getctime(absdirpath)) > 14400: # remove if older than 4 hours
                kobold_itemcheck1 = os.path.join(absdirpath, 'koboldcpp_default.dll')
                kobold_itemcheck2 = os.path.join(absdirpath, 'koboldcpp_default.so')
                kobold_itemcheck3 = os.path.join(absdirpath, 'koboldcpp.py')
                kobold_itemcheck4 = os.path.join(absdirpath, 'cublasLt64_11.dll')
                kobold_itemcheck5 = os.path.join(absdirpath, 'cublas64_11.dll')
                if os.path.exists(kobold_itemcheck1) or os.path.exists(kobold_itemcheck2) or os.path.exists(kobold_itemcheck3) or (os.path.exists(kobold_itemcheck4) and os.path.exists(kobold_itemcheck5)):
                    try:
                        shutil.rmtree(absdirpath)
                        print(f"Deleted orphaned pyinstaller dir: {absdirpath}")
                    except Exception as e:
                        print(f"Error deleting orphaned pyinstaller dir: {absdirpath}: {e}")

def sanitize_string(input_string):
    # alphanumeric characters, dots, dashes, and underscores
    sanitized_string = re.sub( r'[^\w\d\.\-_]', '', input_string)
    return sanitized_string

def resolve_huggingface_xet_url(input_url):
    global nocertify
    if "https://huggingface.co/" not in input_url or "/resolve/" not in input_url:
        return input_url

    ssl_cert_dir = os.environ.get('SSL_CERT_DIR')
    if not ssl_cert_dir and not nocertify and os.name != 'nt':
        os.environ['SSL_CERT_DIR'] = '/etc/ssl/certs'

    def resolve_with_context(ssl_context=None):
        req = urllib.request.Request(input_url, headers={'User-Agent': 'Mozilla/5.0'}, method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=10, context=ssl_context) as response:
                return response.geturl()
        except Exception:
            req = urllib.request.Request(input_url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10, context=ssl_context) as response:
                return response.geturl()

    try:
        resolved_url = resolve_with_context()
    except Exception as first_error:
        try:
            import ssl
            resolved_url = resolve_with_context(ssl._create_unverified_context())
        except Exception as e:
            print(f"Could not pre-resolve Hugging Face URL, using original URL: {first_error}; {e}")
            return input_url
    # resolved_host = urllib.parse.urlparse(resolved_url).netloc.lower()
    if ("xet-bridge" in resolved_url) and resolved_url != input_url:
        utfprint(f"Resolved Hugging Face xet URL to {resolved_url}", 0)
        return resolved_url
    return input_url

def downloader_internal(input_url, output_filename, capture_output, min_file_size=64): # 64 bytes required by default
    download_dir_path = args.downloaddir
    if "https://huggingface.co/" in input_url and "/blob/main/" in input_url:
        input_url = input_url.replace("/blob/main/", "/resolve/main/")
    if download_dir_path:
        download_dir_path = os.path.abspath(download_dir_path)
        os.makedirs(download_dir_path, exist_ok=True)
    if output_filename != "auto" and download_dir_path and not os.path.isabs(output_filename):
        output_filename = os.path.join(download_dir_path, output_filename)
    if output_filename == "auto":
        filename = os.path.basename(input_url).split('?')[0].split('#')[0]
        if download_dir_path:
            output_filename = os.path.join(download_dir_path, filename)
        else:
            cwd = os.getcwd()
            non_writable = False
            if os.name == "nt":
                parts = [p.lower() for p in os.path.normpath(cwd).split(os.sep)]
                if "windows" in parts and ("system32" in parts or "syswow64" in parts):
                    non_writable = True
            if not non_writable:
                output_filename = filename
            else:
                exe_dir = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else getdirpath()
                output_filename = os.path.join(exe_dir, filename)
    incomplete_dl_exist = (os.path.exists(output_filename+".aria2") and os.path.getsize(output_filename+".aria2") > 16)
    if os.path.exists(output_filename) and os.path.getsize(output_filename) > min_file_size and not incomplete_dl_exist:
        print(f"{output_filename} already exists, using existing file.")
        return output_filename
    print(f"Downloading {input_url}", flush=True)

    dl_success = False
    out_dir = os.path.dirname(os.path.abspath(output_filename)) or os.getcwd()
    out_name = os.path.basename(output_filename)
    download_url = resolve_huggingface_xet_url(input_url)
    aria2_candidates = []
    if os.name == 'nt':
        a2cexe = get_kcpp_bin_path("aria2c-win.exe")
        if os.path.exists(a2cexe):  # on windows try using embedded aria2c
            aria2_candidates.append((a2cexe, "aria2c-win"))
    if shutil.which("aria2c") is not None:
        aria2_candidates.append(("aria2c", "aria2c"))
    aria2_args = [
        "-x", "16", "-s", "16",
        "--summary-interval=10", "--console-log-level=error", "--log-level=error",
        "--download-result=default", "--continue=true", "--allow-overwrite=true",
        "--file-allocation=none", "--max-tries=3", "--retry-wait=5",
        "-d", out_dir, "-o", out_name, download_url
    ]
    skip_cert_check = bool(args.nocertify)
    if skip_cert_check:
        aria2_args.insert(0, "--check-certificate=false")
    for aria2_exe, aria2_name in aria2_candidates:
        if dl_success:
            break
        try:
            rc = subprocess.run([aria2_exe, *aria2_args],
                capture_output=capture_output, text=True, check=True, encoding='utf-8')
            dl_success = (rc.returncode == 0 and os.path.exists(output_filename) and os.path.getsize(output_filename) > min_file_size)
        except subprocess.CalledProcessError as e:
            print(f"{aria2_name} failed: {e}")

    try:
        if not dl_success and shutil.which("curl") is not None:
            rc = subprocess.run(["curl", *(["--insecure"] if skip_cert_check else []), "-fLo", output_filename, download_url],
                capture_output=capture_output, text=True, check=True, encoding="utf-8")
            dl_success = (rc.returncode == 0 and os.path.exists(output_filename) and os.path.getsize(output_filename) > min_file_size)
    except subprocess.CalledProcessError as e:
        print(f"curl failed: {e}")

    try:
        if not dl_success and shutil.which("wget") is not None:
            rc = subprocess.run(["wget", *(["--no-check-certificate"] if skip_cert_check else []), "-O", output_filename, download_url],
                capture_output=capture_output, text=True, check=True, encoding="utf-8")
            dl_success = (rc.returncode == 0 and os.path.exists(output_filename) and os.path.getsize(output_filename) > min_file_size)
    except subprocess.CalledProcessError as e:
        print(f"wget failed: {e}")

    if not dl_success:
        print("Could not find suitable download software, or all download methods failed. Please install aria2, curl, or wget.")
        return None

    return output_filename


def download_model_from_url(url, permitted_types=[".gguf",".safetensors", ".ggml", ".bin"], min_file_size=64,handle_multipart=False):
    if url and url!="":
        if url.endswith("?download=true"):
            url = url.replace("?download=true","")
        end_ext_ok = False
        for t in permitted_types:
            if url.endswith(t):
                end_ext_ok = True
                break
        if ((url.startswith("http://") or url.startswith("https://")) and end_ext_ok):
            dlfile = downloader_internal(url, "auto", False, min_file_size)
            if handle_multipart and "-00001-of-00" in url: #handle multipart files up to 9 parts
                match = re.search(r'-(\d{5})-of-(\d{5})\.', url)
                if match:
                    total_parts = int(match.group(2))
                    if total_parts > 1 and total_parts <= 999:
                        current_part = 1
                        base_url = url
                        for part_num in range(current_part + 1, total_parts + 1):
                            part_str = f"-{part_num:05d}-of-{total_parts:05d}"
                            new_url = re.sub(r'-(\d{5})-of-(\d{5})', part_str, base_url)
                            downloader_internal(new_url, "auto", False, min_file_size)
            return dlfile
    return None

def analyze_gguf_model(args,filename):
    try:
        stime = datetime.now()
        if os.path.splitext(filename)[1].lower() == '.safetensors':
            dump_safetensors_metadata(filename)
        else:
            dump_gguf_metadata(filename)
        atime = (datetime.now() - stime).total_seconds()
        print(f"---\nAnalyzing completed in {atime:.2f}s.\n---",flush=True)
    except Exception as e:
        print(f"Cannot Analyze File: {e}")
    return

def analyze_gguf_model_wrapper(filename=""):
    if not filename or filename=="":
        try:
            filename = zentk_askopenfilename(title="Select GGUF or safetensors file to analyze")
        except Exception as e:
            print(f"Cannot select file to analyze: {e}")
    if not filename or filename=="" or not os.path.exists(filename):
        print("Selected model file not found. Please select a valid GGUF or safetensors file to analyze.")
        return
    print("---")
    print(f"Analyzing {filename}, please wait...\n---",flush=True)
    dumpthread = threading.Thread(target=analyze_gguf_model, args=(args,filename))
    dumpthread.start()


def get_kobold_agent_path():
    base_path = getattr(sys, '_MEIPASS', getdirpath())
    return os.path.join(base_path, "kcpp_agent.py")


def run_bundled_kobold_agent(base_url=None, api_key=None, load_session=None,
                             request_timeout=None, no_certify=False):
    """Run the bundled agent script inside a frozen KoboldCpp process."""
    agent_path = get_kobold_agent_path()
    if not os.path.isfile(agent_path):
        raise FileNotFoundError(f"Kobold Agent script not found: {agent_path}")

    # A normal import also lets PyInstaller collect the agent's stdlib imports.
    import kcpp_agent
    old_argv = sys.argv
    try:
        sys.argv = [agent_path]
        if base_url:
            sys.argv.extend(["--base-url", base_url])
        if api_key:
            sys.argv.extend(["--api-key", api_key])
        if load_session:
            sys.argv.extend(["--load-session", load_session])
        if request_timeout is not None:
            sys.argv.extend(["--request-timeout", str(request_timeout)])
        if no_certify:
            sys.argv.append("--nocertify")
        kcpp_agent.main()
    finally:
        sys.argv = old_argv


def launch_kobold_agent_terminal(base_url=None, api_key=None, same_terminal=False,
                                 load_session=None, request_timeout=None,
                                 no_certify=False):
    """Run the agent in a new or existing terminal, using the bundled runner when frozen."""
    agent_path = get_kobold_agent_path()
    if not os.path.isfile(agent_path):
        print(f"Cannot launch Kobold Agent: script not found at {agent_path}")
        return False

    is_frozen = getattr(sys, 'frozen', False)
    command = ([sys.executable, "--run-bundled-agent"] if is_frozen
               else [sys.executable, agent_path])
    if base_url:
        command.extend(["--agent-base-url" if is_frozen else "--base-url", base_url])
    if api_key:
        command.extend(["--agent-api-key" if is_frozen else "--api-key", api_key])
    if load_session:
        command.extend(["--agentload" if is_frozen else "--load-session", load_session])
    if request_timeout is not None:
        command.extend(["--reqtimeout" if is_frozen else "--request-timeout", str(request_timeout)])
    if no_certify:
        command.append("--nocertify")

    try:
        if same_terminal:
            # Keep the child's terminal handles while silencing server output,
            # including native library prints, for the duration of the session.
            suppress_stdout()
            try:
                subprocess.run(command, cwd=os.getcwd(), stdout=saved_stdout,
                               stderr=saved_stderr, check=True)
            finally:
                restore_stdout()
            return True
        if os.name == 'nt':
            # Prefer Windows Terminal's Unicode/font fallback support over a
            # fresh classic console, which may have different fonts from CMD.
            terminal_path = shutil.which("wt.exe")
            # wt treats semicolons as command separators, even within arguments.
            # Use the direct launcher for these paths/credentials to preserve them.
            if terminal_path and not any(";" in value for value in [os.getcwd(), *command]):
                try:
                    terminal_process = subprocess.Popen(
                        [terminal_path, "-w", "-1", "new-tab", "-d", os.getcwd(), *command],
                        cwd=os.getcwd(), creationflags=subprocess.CREATE_NO_WINDOW)
                    try:
                        if terminal_process.wait(timeout=3) == 0:
                            return True
                    except subprocess.TimeoutExpired:
                        # Some versions keep the launcher alive with the window.
                        return True
                except OSError:
                    pass  # An unavailable/broken execution alias can still be on PATH.
            subprocess.Popen(command, cwd=os.getcwd(), creationflags=subprocess.CREATE_NEW_CONSOLE)
        elif sys.platform == 'darwin':
            shell_command = f"cd {shlex.quote(os.getcwd())} && exec {shlex.join(command)}"
            apple_script = f'tell application "Terminal" to do script {json.dumps(shell_command)}'
            subprocess.Popen(["osascript", "-e", apple_script], start_new_session=True)
        else:
            # Frozen Linux builds prepend their extraction directory to
            # LD_LIBRARY_PATH.  Do not leak those bundled libraries into a
            # system terminal emulator: mixing them with the terminal's system
            # libraries can produce loader errors (for example, Cairo failing
            # to resolve FreeType symbols) before the agent is ever started.
            terminal_env = os.environ.copy()
            if is_frozen:
                original_library_path = terminal_env.get("LD_LIBRARY_PATH_ORIG")
                if original_library_path is not None:
                    terminal_env["LD_LIBRARY_PATH"] = original_library_path
                else:
                    terminal_env.pop("LD_LIBRARY_PATH", None)
                # Give the agent its own extracted files, even if this launcher
                # exits. Set this on the command so terminal-server handoffs
                # cannot lose it when forwarding to an existing terminal.
                command = ["env", "PYINSTALLER_RESET_ENVIRONMENT=1", *command]

            terminal_commands = [
                ("x-terminal-emulator", ["-e"]),
                ("gnome-terminal", ["--"]),
                ("konsole", ["-e"]),
                ("mate-terminal", ["--"]),
                ("xfce4-terminal", ["-x"]),
                ("xterm", ["-e"]),
            ]
            attempted = set()
            failures = []
            for terminal, terminal_args in terminal_commands:
                terminal_path = shutil.which(terminal)
                if not terminal_path:
                    continue
                # Distributions often link x-terminal-emulator to xterm. Do not
                # retry the same broken terminal under a second name.
                resolved_path = os.path.realpath(terminal_path)
                if resolved_path in attempted:
                    continue
                attempted.add(resolved_path)
                # xterm's default bitmap font is often absent in minimal Linux
                # installations; request a fontconfig-backed font instead.
                launch_args = (["-fa", "monospace"] if os.path.basename(resolved_path) == "xterm" else []) + terminal_args
                try:
                    terminal_process = subprocess.Popen(
                        [terminal_path, *launch_args, *command],
                        cwd=os.getcwd(), env=terminal_env, start_new_session=True)
                    try:
                        exit_code = terminal_process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        return True  # The terminal is still open.
                    if exit_code == 0:
                        return True  # Some terminals hand off to a background process.
                    failures.append(f"{terminal} exited with code {exit_code}")
                except OSError as exc:
                    failures.append(f"{terminal}: {exc}")
            if failures:
                print(f"Cannot launch Kobold Agent: {'; '.join(failures)}.")
            else:
                print("Cannot launch Kobold Agent: no supported terminal emulator was found.")
            manual_command = ([sys.executable, "--run-bundled-agent"] if is_frozen
                              else [sys.executable, agent_path])
            if request_timeout is not None:
                manual_command.extend(["--reqtimeout" if is_frozen else "--request-timeout",
                                       str(request_timeout)])
            if no_certify:
                manual_command.append("--nocertify")
            print(f"Try running this in an existing terminal: {shlex.join(manual_command)}")
            return False
        return True
    except Exception as e:
        print(f"Cannot launch Kobold Agent: {e}")
        return False


def launch_kobold_agent_after_mcp_load(
    mcp_load_thread, base_url=None, api_key=None, same_terminal=False, load_session=None,
    request_timeout=None, no_certify=False
):
    """Briefly wait for a complete MCP tool list, then launch regardless."""
    if mcp_load_thread is not None:
        if mcp_load_thread.is_alive():
            print("Waiting for MCP servers to finish loading before launching KoboldCpp Agent...")
        mcp_load_thread.join(timeout=MCP_AGENT_LAUNCH_WAIT_SECONDS)
        if mcp_load_thread.is_alive():
            print(
                f"MCP servers are still loading after {MCP_AGENT_LAUNCH_WAIT_SECONDS} seconds; "
                "launching KoboldCpp Agent anyway. Use /clear after loading finishes "
                "to refresh MCP tools."
            )
    return launch_kobold_agent_terminal(
        base_url, api_key, same_terminal, load_session, request_timeout, no_certify
    )


def register_koboldcpp():
    try:
        exe_path = ""
        if getattr(sys, 'frozen', False):
            exe_path = sys.executable
        if os.name == 'nt' and exe_path!="":
            confirmyes = show_gui_yesnobox("Confirm Add File Extensions","Do you want to register KoboldCpp as the default file associations for .gguf, .kcpps, .kcppt and .ggml files?",icon="question")
            if confirmyes == 'yes':
                import winreg
                print(f"Registering file associations to {exe_path}")
                entries = [
                    (r"Software\Classes\KoboldCpp\DefaultIcon", "", f"{exe_path},0"),
                    (r"Software\Classes\KoboldCpp\shell\Open\command", "", f'"{exe_path}" "%1" --singleinstance'),
                    (r"Software\Classes\KoboldCpp\shell\Edit\command", "", f'"{exe_path}" "%1" --singleinstance --showgui'),
                    (r"Software\Classes\.gguf", "", "KoboldCpp"),
                    (r"Software\Classes\.kcpps", "", "KoboldCpp"),
                    (r"Software\Classes\.kcppt", "", "KoboldCpp"),
                    (r"Software\Classes\.ggml", "", "KoboldCpp"),
                ]
                for key_path, value_name, value_data in entries:
                    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path) as key:
                        winreg.SetValueEx(key, value_name, 0, winreg.REG_SZ, value_data)
                print("KoboldCpp file associations registered successfully.")
        else:
            show_gui_msgbox("Cannot Set File Association","File Associations only available for Windows standalone executables.")
    except Exception as e:
        print(f"Register Extensions: An error occurred: {e}")

def _close_mcp_connections_after_drain(connections, wait_seconds=180):
    """Close retired stdio MCP processes only after their in-flight calls drain."""
    for conn in connections or []:
        client = conn.get("client") if isinstance(conn, dict) else None
        process = getattr(client, "process", None)
        if process is None:
            continue
        deadline = time.time() + max(1, int(wait_seconds))
        pending_lock = getattr(client, "_pending_lock", None)
        while time.time() < deadline:
            try:
                if pending_lock is None:
                    break
                with pending_lock:
                    pending_count = len(getattr(client, "_pending", {}))
                if pending_count == 0:
                    break
            except Exception:
                break
            time.sleep(0.25)
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
        except Exception as close_error:
            print(f"[MCP] Could not close retired provider {conn.get('name', 'unknown')}: {close_error}")


def _run_initial_mcp_load(initial_args):
    """Serialize startup discovery against user-requested in-process reloads."""
    with mcp_reload_lock:
        return load_mcp_async(initial_args)


def _run_backend_mcp_reload(reload_args):
    """Background worker for the authenticated /api/extra/mcp/reload endpoint."""
    global mcp_reload_state
    try:
        result = load_mcp_async(reload_args, replace_existing=True)
        completed_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
        with mcp_reload_state_lock:
            mcp_reload_state.update({
                'status': 'complete' if result.get('ok') else 'failed',
                'message': result.get('message', 'Backend MCP reload finished.'),
                'completed_at': completed_at,
                'provider_count': int(result.get('provider_count', 0)),
                'tool_count': int(result.get('tool_count', 0)),
                'providers': result.get('providers', []),
            })
    except Exception as exc:
        print(f"[MCP] Backend MCP reload failed: {exc}")
        with mcp_reload_state_lock:
            mcp_reload_state.update({
                'status': 'failed',
                'message': f"Backend MCP reload failed: {type(exc).__name__}: {exc}",
                'completed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            })
    finally:
        mcp_reload_lock.release()


def load_mcp_async(args, replace_existing=False):
    """Load and discover MCP providers; optionally atomically hot-swap live connections.

    New connections are built and initialized off to the side. A reload never
    clears the live provider list merely because a config file could not be
    parsed or every newly configured server failed to initialize.
    """
    global mcp_connections, mcp_lock
    if not getattr(args, "mcpfile", None):
        message = "No MCP configuration file is configured."
        print(f"[MCP] {message}")
        return {"ok": False, "message": message, "provider_count": len(_mcp_connections_snapshot()), "tool_count": 0, "providers": []}

    filepath = os.path.abspath(args.mcpfile)
    if not filepath.lower().endswith(".json"):
        filepath += ".json"
    mcp_config_dir = os.path.dirname(filepath) or os.getcwd()
    new_connections = []
    provider_errors = []
    kobold_config = {}

    try:
        print(f"MCP start loading json file at '{filepath}'...")
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            raise ValueError("MCP config must be a JSON object")

        # The optional Kobold namespace adds routing preferences and core hooks.
        kobold_config = loaded.get("kobold", {})
        if not isinstance(kobold_config, dict):
            kobold_config = {}

        servers = loaded.get("mcpServers")
        if not isinstance(servers, dict):
            servers_vs_code = loaded.get("servers")
            if isinstance(servers_vs_code, dict):
                servers = servers_vs_code
            else:
                raise ValueError("MCP config missing 'mcpServers' object")

        for name, cfg in servers.items():
            client = None
            try:
                print(f"Connecting to MCP Server {name}...")
                if not isinstance(cfg, dict):
                    raise ValueError(f"MCP server '{name}' must be an object")
                mcpurl = cfg.get("url", "")
                mcpcmd = cfg.get("command", "")
                if mcpcmd and not mcpurl:
                    mcpargs = cfg.get("args", [])
                    mcpenv = cfg.get("env", {})
                    client = MCPStdioClient(command=mcpcmd, largs=mcpargs, env=mcpenv, cwd=mcp_config_dir)
                elif mcpurl:
                    mcp_ua = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/109.0.0.0 Safari/537.36'
                    headers = dict(cfg.get("headers", {}) or {})
                    headers.setdefault('User-Agent', mcp_ua)
                    client = MCPHTTPClient(url=mcpurl, headers=headers)
                else:
                    raise ValueError(f"MCP server '{name}' missing 'command' and 'url'")
                new_connections.append({
                    "client": client, "tools": [], "name": name, "server_info": {},
                    "discovery_status": "connecting", "last_error": "",
                })
            except Exception as exc:
                provider_errors.append({"name": str(name), "status": "connection_failed", "tool_count": 0, "error": str(exc)[:500]})
                print(f"MCP Init Error ({name}): {exc}")

        # Initialize and discover tools only on the staged connections.
        for conn in list(new_connections):
            try:
                init_payload = {
                    "jsonrpc": "2.0",
                    "id": random.randint(1000000, 9999999),
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "koboldcpp", "version": "1.0.0"},
                    },
                }
                notif_payload = {"jsonrpc": "2.0", "method": "notifications/initialized"}
                resp1 = conn["client"].send(init_payload)
                if not isinstance(resp1, dict) or "result" not in resp1:
                    conn["discovery_status"] = "initialize_failed"
                    conn["last_error"] = str((resp1 or {}).get("error", "MCP initialize returned no result"))
                    continue

                conn["client"].send(notif_payload, await_response=False)
                conn["server_info"] = resp1.get("result", {}).get("serverInfo", {})
                discovered_tools = []
                cursor = None
                seen_cursors = set()
                max_pages = 100
                max_tools = 20000
                for page_index in range(max_pages):
                    page_payload = {
                        "jsonrpc": "2.0",
                        "id": random.randint(1000000, 9999999),
                        "method": "tools/list",
                        "params": {"cursor": cursor} if cursor else {},
                    }
                    page_response = conn["client"].send(page_payload)
                    page_result = page_response.get("result") if isinstance(page_response, dict) else None
                    if not isinstance(page_result, dict) or not isinstance(page_result.get("tools"), list):
                        raise RuntimeError(f"MCP tools/list page {page_index + 1} returned an invalid response")
                    discovered_tools.extend(
                        tool for tool in page_result["tools"]
                        if isinstance(tool, dict) and isinstance(tool.get("name"), str)
                    )
                    if len(discovered_tools) > max_tools:
                        raise RuntimeError(f"MCP provider exceeded the {max_tools}-tool discovery safety limit")
                    next_cursor = page_result.get("nextCursor")
                    if not next_cursor:
                        break
                    next_cursor = str(next_cursor)
                    if next_cursor in seen_cursors:
                        raise RuntimeError("MCP tools/list pagination returned a repeated cursor")
                    seen_cursors.add(next_cursor)
                    cursor = next_cursor
                else:
                    raise RuntimeError(f"MCP tools/list exceeded the {max_pages}-page safety limit")

                with mcp_lock:
                    conn["tools"] = discovered_tools
                    conn["discovery_status"] = "complete"
                    conn["last_error"] = ""
                print(f"[MCP] {conn.get('name')}: discovered {len(discovered_tools)} tools across paginated tools/list.")
            except Exception as exc:
                conn["discovery_status"] = "failed"
                conn["last_error"] = str(exc)
                print(f"MCP Setup Error ({conn.get('name', 'unknown')}): {exc}")

        configured_count = len(servers)
        successful_connections = sum(1 for conn in new_connections if conn.get("discovery_status") == "complete")
        if replace_existing and configured_count > 0 and successful_connections == 0:
            # Keep the currently working backend catalog if every replacement
            # provider failed. The UI receives the diagnostics and can retry.
            failed_provider_details = provider_errors + [
                {"name": conn.get("name", "unknown"), "status": conn.get("discovery_status", "failed"),
                 "tool_count": len(conn.get("tools", [])), "error": str(conn.get("last_error", ""))[:500]}
                for conn in new_connections
            ]
            threading.Thread(
                target=_close_mcp_connections_after_drain,
                args=(new_connections,), daemon=True,
                name="KoboldCpp-MCP-Candidate-Cleanup",
            ).start()
            return {
                "ok": False,
                "message": "All newly configured MCP providers failed to connect or initialize; the previously active backend MCP connections were kept unchanged.",
                "provider_count": len(_mcp_connections_snapshot()),
                "tool_count": sum(len(item.get("tools", [])) for item in _mcp_connections_snapshot()),
                "providers": failed_provider_details,
            }

        # Commit the new provider set atomically so new requests see either the
        # old catalog or the replacement, never a half-built list. During a
        # partial refresh, keep the prior working connection for any configured
        # provider whose replacement failed; successful providers are still
        # updated and providers removed from the config are retired.
        old_connections = []
        candidate_cleanup = []
        if replace_existing:
            previous_connections = _mcp_connections_snapshot()
            previous_by_name = {str(item.get("name", "")): item for item in previous_connections}
            candidates_by_name = {str(item.get("name", "")): item for item in new_connections}
            errors_by_name = {str(item.get("name", "")): item for item in provider_errors}
            committed_connections = []
            provider_status = []
            for configured_name in servers.keys():
                name = str(configured_name)
                candidate = candidates_by_name.get(name)
                if candidate and candidate.get("discovery_status") == "complete":
                    committed_connections.append(candidate)
                    provider_status.append({
                        "name": name, "status": "complete",
                        "tool_count": len(candidate.get("tools", [])), "error": "",
                    })
                    continue

                prior = previous_by_name.get(name)
                error_text = (
                    str(candidate.get("last_error", "")) if candidate else
                    str(errors_by_name.get(name, {}).get("error", "Provider connection failed."))
                )
                if prior and prior.get("discovery_status") == "complete":
                    committed_connections.append(prior)
                    if candidate:
                        candidate_cleanup.append(candidate)
                    provider_status.append({
                        "name": name, "status": "previous_connection_retained",
                        "tool_count": len(prior.get("tools", [])),
                        "error": error_text[:500],
                    })
                elif candidate:
                    committed_connections.append(candidate)
                    provider_status.append({
                        "name": name, "status": candidate.get("discovery_status", "failed"),
                        "tool_count": len(candidate.get("tools", [])),
                        "error": error_text[:500],
                    })
                else:
                    provider_status.append({
                        "name": name, "status": "connection_failed", "tool_count": 0,
                        "error": error_text[:500],
                    })

            committed_ids = {id(item) for item in committed_connections}
            candidate_cleanup.extend(item for item in new_connections if id(item) not in committed_ids and item not in candidate_cleanup)
            old_ids = {id(item) for item in previous_connections}
            old_connections = [item for item in previous_connections if id(item) not in committed_ids]
            with mcp_lock:
                mcp_connections[:] = committed_connections
        else:
            with mcp_lock:
                mcp_connections.extend(new_connections)
            provider_status = [
                {"name": conn.get("name", "unknown"),
                 "status": conn.get("discovery_status", "unknown"),
                 "tool_count": len(conn.get("tools", [])),
                 "error": str(conn.get("last_error", ""))[:500]}
                for conn in new_connections
            ] + provider_errors

        try:
            mcp_capability_registry.configure(kobold_config)
        except MCPConfigurationError as config_error:
            print(f"[MCP Capabilities] Ignoring invalid optional kobold configuration: {config_error}")
            mcp_capability_registry.configure({})

        retired_connections = old_connections + candidate_cleanup
        if retired_connections:
            threading.Thread(
                target=_close_mcp_connections_after_drain,
                args=(retired_connections,), daemon=True,
                name="KoboldCpp-MCP-Retired-Cleanup",
            ).start()

        summary = mcp_capability_registry.describe()
        print(
            f"Completed load of MCP json file at '{filepath}'. Open-world catalog: "
            f"{summary.get('provider_count', 0)} providers, {summary.get('tool_count', 0)} tools, "
            f"{summary.get('unclassified_count', 0)} unclassified."
        )
        retained_count = sum(1 for item in provider_status if item.get("status") == "previous_connection_retained")
        return {
            "ok": True,
            "message": (
                f"Loaded backend MCP configuration for {configured_count} provider(s); "
                f"{successful_connections} replacement provider(s) completed discovery."
                + (f" Retained {retained_count} previous working connection(s) where refresh failed." if retained_count else "")
            ),
            "provider_count": int(summary.get("provider_count", 0)),
            "tool_count": int(summary.get("tool_count", 0)),
            "providers": provider_status,
        }
    except Exception as exc:
        if new_connections:
            threading.Thread(
                target=_close_mcp_connections_after_drain,
                args=(new_connections,), daemon=True,
                name="KoboldCpp-MCP-Failed-Cleanup",
            ).start()
        print(f"Failed to parse/load MCP json file at '{filepath}': {exc}")
        return {
            "ok": False,
            "message": f"Failed to load MCP configuration: {type(exc).__name__}: {exc}",
            "provider_count": len(_mcp_connections_snapshot()),
            "tool_count": sum(len(item.get("tools", [])) for item in _mcp_connections_snapshot()),
            "providers": provider_errors,
        }


def unregister_koboldcpp():
    try:
        if os.name == 'nt':
            confirmyes = show_gui_yesnobox("Confirm Remove File Extensions","Do you want to unregister KoboldCpp as the default file associations for .gguf, .kcpps, .kcppt and .ggml files?",icon="question")
            if confirmyes == 'yes':
                import winreg
                keys_to_delete = [
                    r"Software\Classes\KoboldCpp\shell\Edit\command",
                    r"Software\Classes\KoboldCpp\shell\Edit",
                    r"Software\Classes\KoboldCpp\shell\Open\command",
                    r"Software\Classes\KoboldCpp\shell\Open",
                    r"Software\Classes\KoboldCpp\shell",
                    r"Software\Classes\KoboldCpp\DefaultIcon",
                    r"Software\Classes\KoboldCpp",
                    r"Software\Classes\.gguf",
                    r"Software\Classes\.kcpps",
                    r"Software\Classes\.kcppt",
                    r"Software\Classes\.ggml",
                ]
                for key_path in keys_to_delete:
                    try:
                        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key_path)
                    except Exception:
                        print(f"Failed to delete registry key: {key_path}")
                print("KoboldCpp file associations unregistered.")
        else:
            show_gui_msgbox("Cannot Set File Association","File Associations only available for Windows standalone executables.")
    except Exception as e:
        print(f"Unregister Extensions: An error occurred: {e}")

def main(launch_args, default_args):
    global args, showdebug, kcpp_instance, exitcounter, using_gui_launcher, sslvalid, global_memory
    args = launch_args #note: these are NOT shared with the child processes!

    if args.run_bundled_agent:
        run_bundled_kobold_agent(
            args.agent_base_url, args.agent_api_key, args.agentload, args.reqtimeout,
            args.nocertify
        )
        return

    standalone_agent_args = cli_arg_overrides and cli_arg_overrides <= {
        "agent", "agentload", "reqtimeout", "nocertify"
    }
    if args.agent and (len(sys.argv) == 2 or standalone_agent_args):
        launch_kobold_agent_terminal(
            load_session=args.agentload,
            request_timeout=args.reqtimeout,
            no_certify=args.nocertify,
        )
        return

    if (args.version) and len(sys.argv) <= 2:
        print(f"{KcppVersion}") # just print version and exit
        return

    if args.testmemory:
        fetch_gpu_properties(True, True, testmemory=True)
        return

    #prevent disallowed combos
    if (args.nomodel or args.benchmark or args.launch or args.admin) and args.cli:
        exit_with_error(1, "Error: --cli cannot be combined with --launch, --nomodel, --admin or --benchmark")
    if (args.rpcmode!="connect" and args.rpctargets):
        exit_with_error(1, "Error: rpctargets can only be used in connect mode")

    args = convert_invalid_args(args)

    temp_hide_print = (args.model_param and (args.prompt and not args.cli) and not args.benchmark and not (args.debugmode >= 1))

    if not temp_hide_print:
        print(f"***\nWelcome to KoboldCpp - Version {KcppVersion}")
    if args.debugmode != 1:
        showdebug = False #not shared with child process!
    if args.debugmode >= 1:
        print("Debug Mode is Enabled!")
        args.quiet = False # verbose outputs

    # assign title to terminal on windows
    try:
        if os.name == 'nt':
            windowtitle = f"KoboldCpp {KcppVersion} Terminal"
            os.system(f'title {windowtitle}')
    except Exception:
        pass

    try:
        delete_old_pyinstaller()  #perform some basic cleanup of old temporary directories
    except Exception as e:
        print(f"Error cleaning up orphaned pyinstaller dirs: {e}")

    if args.unpack:
        unpack_to_dir(args.unpack)
        return

    if args.analyze:
        analyze_gguf_model_wrapper(args.analyze)
        return

    cfgname = ""
    initial_config_path = ""
    if args.config and len(args.config)==1: #handle initial config loading for launch
        cfgname = args.config[0] #store first so baseconfig wont overwrite it

    if cfgname: #handle initial config loading for launch
        if isinstance(cfgname, str):
            dlfile = download_model_from_url(cfgname,[".kcpps",".kcppt"])
            if dlfile:
                cfgname = dlfile
        if isinstance(cfgname, str) and os.path.exists(cfgname):
           load_config_cli(cfgname)
           initial_config_path = cfgname
        elif args.ignoremissing:
            print("Ignoring missing kcpp config file...")
        else:
            exitcounter = 999
            exit_with_error(2,"Specified kcpp config file invalid or not found.")

    # --port only sets args.port, but the GUI tracks port_param, so mirror it there before convert_invalid_args syncs the two
    if args.port != defaultport:
        args.port_param = args.port

    args = convert_invalid_args(args)

    #positional handling for kcpps files (drag and drop)
    if args.model_param and args.model_param!="" and (args.model_param.lower().endswith('.kcpps') or args.model_param.lower().endswith('.kcppt') or args.model_param.lower().endswith('.kcpps?download=true') or args.model_param.lower().endswith('.kcppt?download=true')):
        dlfile = download_model_from_url(args.model_param,[".kcpps",".kcppt"]) # maybe download from url
        if dlfile:
            args.model_param = dlfile
        initial_config_path = args.model_param
        load_config_cli(args.model_param)

    if args.exportconfig:
        save_config_cli(args.exportconfig,False)
        return
    if args.exporttemplate:
        save_config_cli(args.exporttemplate,True)
        return

    # show the GUI launcher if a model was not provided. A recovery launch must
    # never fall through to interactive model selection: the saved effective
    # config is authoritative, and a missing model should fail visibly instead.
    if args.showgui or not has_valid_model():
        if getattr(args, "device_recovery_restored", False):
            exit_with_error(2, "Device recovery restored its launch state, but no valid model/configuration was found. The model-selection GUI was suppressed to avoid silently starting a different configuration.", title="Device Recovery Configuration Error")
        #give them a chance to pick a file
        print("For command line arguments, please run --help in the terminal.")
        print("Note: The GUI mode is not accessible to screen readers.")
        print("***")
        try:
            show_gui()
            # Collect GUI reference cycles on the Tk thread, after show_gui's locals are released.
            import gc
            gc.collect()
        except Exception as ex:
            exitcounter = 999
            ermsg = "Reason: " + str(ex) + "\nFile selection GUI unsupported.\ncustomtkinter python module required!\n\nYou must use the command line instead, e.g. python ./koboldcpp.py --help"
            show_gui_msgbox("Warning, GUI failed to start",ermsg)
            if args.skiplauncher:
                print("Note: In order to use --skiplauncher, you need to specify a model with --model")
            time.sleep(3)
            sys.exit(2)

    apply_agent_launch_safeguards(args)

    # Validate before starting the router or tunnel, including PEM parsing/key matching.
    sslvalid = create_server_ssl_context(args.ssl) is not None

    args.proxy_port = None #normally unused
    if args.autoswapmode:
        if not args.routermode:
            print("\nWARNING: Autoswap mode requires router, enabling router...")
            args.routermode = True
    if args.routermode:
        if not args.admin:
            print("\nWARNING: Router mode requires admin, enabling admin...")
            args.admin = True
        # setup router mode, find a usable high port swap the port
        newport = 15001
        for prt in range(15001,15011):
            if not is_port_in_use(prt):
                newport = prt
                break
        args.proxy_port = args.port_param
        args.port = args.port_param = newport
        if args.singleinstance and is_port_in_use(args.proxy_port):
            try:
                print(f"Warning: Port {args.proxy_port} already appears to be in use by another program.")
                print(f"Attempting to request shutdown of previous instance on port {args.proxy_port}...")
                shutdownreq = make_url_request(f'http://localhost:{args.proxy_port}/api/extra/shutdown',{},timeout=5)
                shutdownok = (shutdownreq and "success" in shutdownreq and shutdownreq["success"] is True)
                time.sleep(2)
                print("Shutdown existing successful!" if shutdownok else "Shutdown existing failed!")
                time.sleep(1)
            except Exception:
                pass
        run_router_proxy(args.proxy_port,newport)

    if args.admin and not args.admindir:
        print("\nWARNING: Admin was set without selecting an admin directory. Selecting current executable directory...")
        autopath = os.path.realpath(__file__)
        if getattr(sys, 'frozen', False):
            autopath = sys.executable
        autopath = os.path.dirname(autopath)
        args.admindir = autopath
        print(f"Admin Directory Set: {autopath}\n")

    if not args.admin: #run in single process mode
        if args.remotetunnel and not args.prompt and not args.benchmark and not args.cli:
            setuptunnel(global_memory, True if args.sdmodel else False, True if (args.musicdiffusion or args.musicllm or args.ttsmodel or args.transcribemodel) else False)
        kcpp_main_process(args,global_memory,using_gui_launcher)
        if global_memory["input_to_exit"]:
            print("===")
            print("Press ENTER key to exit.", flush=True)
            input()
    else:  # manager command queue for admin mode
        with multiprocessing.Manager() as mp_manager:
            initial_model = get_initial_admin_model(initial_config_path, args.admindir)
            global_memory = mp_manager.dict({"tunnel_url": "", "restart_target":"", "input_to_exit":False, "load_complete":False, "restart_override_base_config":"", "last_active_timestamp":datetime.now(), "triggered_sleeping":False, "current_model":initial_model, "base_config":"", "swapReqType": None, "loadedReqTypes": [], "autoswapmode": False, "device_loss_recovery_enabled": os.environ.get("KCPP_DEVICE_LOSS_RECOVERY", "0").strip().lower() in ("1", "true", "yes", "on"), "device_loss_recovery_retry": False})

            if args.remotetunnel and not args.prompt and not args.benchmark and not args.cli:
                setuptunnel(global_memory, True if args.sdmodel else False, True if (args.musicdiffusion or args.musicllm or args.ttsmodel or args.transcribemodel) else False)

            # invoke the main koboldcpp process
            original_args = copy.deepcopy(args)

            kcpp_instance = multiprocessing.Process(target=kcpp_main_process,kwargs={"launch_args": args, "g_memory": global_memory, "gui_launcher": using_gui_launcher})
            kcpp_instance.daemon = True
            kcpp_instance.start()

            fault_recovery_mode = False #if a config reload fails, recover back to old settings

            while True: # keep the manager alive
                try:
                    restart_target = ""
                    restart_override_base_config = ""
                    if not kcpp_instance or not kcpp_instance.is_alive():
                        if fault_recovery_mode:
                            #attempt to recover
                            print("Attempting to recover to safe mode, launching known-good config...")
                            fault_recovery_mode = False
                            args = copy.deepcopy(original_args) #restore known good original launcher args
                            if kcpp_instance:
                                kcpp_instance.terminate()
                                kcpp_instance.join(timeout=10)  # Ensure process is stopped
                                kcpp_instance = None
                            global_memory["restart_target"] = ""
                            global_memory["restart_override_base_config"] = ""
                            global_memory["swapReqType"] = None
                            global_memory["loadedReqTypes"] = []
                            kcpp_instance = multiprocessing.Process(target=kcpp_main_process,kwargs={"launch_args": args, "g_memory": global_memory, "gui_launcher": False})
                            kcpp_instance.daemon = True
                            kcpp_instance.start()
                            time.sleep(3)
                        else:
                            break # kill the program
                    if fault_recovery_mode and global_memory["load_complete"]:
                        fault_recovery_mode = False
                    restart_target = global_memory["restart_target"]
                    restart_override_base_config = global_memory["restart_override_base_config"]
                    activity = global_memory.copy()
                    last_active = activity["last_active_timestamp"]
                    if last_active and args.adminunloadtimeout>0 and not activity.get("active_requests", 0):
                        curtime = datetime.now()
                        elapsedtime = curtime - last_active
                        time_since_last_active = elapsedtime.total_seconds()
                        if time_since_last_active > args.adminunloadtimeout:
                            if args.autoswapmode:
                                if global_memory["swapReqType"] is not None and global_memory["swapReqType"] != "nomodel":
                                    print(f"[Unload Timeout] Inactive for over {time_since_last_active}s, unloading models via autoswap...")
                                    global_memory["swapReqType"] = "nomodel"
                                    global_memory["triggered_sleeping"] = True
                                    restart_target = global_memory["current_model"]
                                    restart_override_base_config = global_memory["base_config"]
                            elif global_memory["current_model"]!="unload_model":
                                print(f"[Unload Timeout] Inactive for over {time_since_last_active}s, unloading models...")
                                restart_target = "unload_model"
                                global_memory["triggered_sleeping"] = True
                    if restart_target!="":
                        overridetxt = ("" if not restart_override_base_config else f" with override config {restart_override_base_config}")
                        print(f"Reloading new model/config: {restart_target}{overridetxt}")
                        global_memory["restart_target"] = ""
                        global_memory["restart_override_base_config"] = ""
                        time.sleep(0.5) #sleep for 0.5s then restart
                        if args.admin and args.admindir:
                            dirpath = os.path.abspath(args.admindir)
                            maintarget_filepath = os.path.abspath(os.path.join(dirpath, restart_target))
                            basecfg_filepath = os.path.abspath(os.path.join(dirpath, restart_override_base_config)) if restart_override_base_config else ""
                            if os.path.commonpath([dirpath, maintarget_filepath]) != dirpath: # Enforce admindir jail
                                print("Security: Invalid restart target path.")
                                continue
                            if basecfg_filepath and os.path.commonpath([dirpath, basecfg_filepath]) != dirpath:
                                print("Security: Invalid override config path.")
                                continue
                            #if override config is not specified, AND baseconfig is, swap it as our override
                            if restart_target!="unload_model" and restart_target!="initial_model" and args.baseconfig and not basecfg_filepath:
                                my_basecfg_path = os.path.abspath(args.baseconfig)
                                if os.path.exists(my_basecfg_path):
                                    basecfg_filepath = my_basecfg_path
                                    print(f"No override config provided, using baseconfig {args.baseconfig}")
                            defaultargs = vars(default_args)
                            if (os.path.exists(maintarget_filepath) or restart_target=="unload_model" or restart_target=="initial_model") and (restart_override_base_config=="" or os.path.exists(basecfg_filepath)):
                                print("Terminating old process...")
                                global_memory["load_complete"] = False
                                global_memory["loadedReqTypes"] = []
                                kcpp_instance.terminate()
                                kcpp_instance.join(timeout=10)  # Ensure process is stopped
                                kcpp_instance = None
                                print("Restarting KoboldCpp...")
                                fault_recovery_mode = True
                                #then, apply the rest of the config stack
                                if restart_target=="unload_model":
                                    reload_from_new_args(defaultargs)
                                    args.model_param = None
                                    args.model = None
                                    args.nomodel = True
                                elif restart_target=="initial_model":
                                    reload_from_new_args(vars(original_args))
                                elif maintarget_filepath.endswith(".gguf") and basecfg_filepath=="":
                                    reload_from_new_args(defaultargs)
                                    args.model_param = maintarget_filepath
                                elif maintarget_filepath.endswith(".gguf") and basecfg_filepath!="":
                                    reload_from_new_args(defaultargs)
                                    reload_new_config(basecfg_filepath,vars(args),True)
                                    args.model_param = maintarget_filepath
                                elif maintarget_filepath and basecfg_filepath and basecfg_filepath!="":
                                    # stuff applied later overwrites stuff applied earlier, if they have the same field names
                                    reload_from_new_args(defaultargs)
                                    reload_new_config(basecfg_filepath,vars(args),True)
                                    reload_new_config(maintarget_filepath,vars(args),True)
                                else:
                                    reload_from_new_args(defaultargs)
                                    reload_new_config(maintarget_filepath,vars(args),True)
                                global_memory["autoswapmode"] = args.autoswapmode
                                if global_memory.get("device_loss_recovery_enabled", False):
                                    os.environ["KCPP_DEVICE_LOSS_RECOVERY"] = "1"
                                else:
                                    os.environ.pop("KCPP_DEVICE_LOSS_RECOVERY", None)
                                if global_memory.get("device_loss_recovery_retry", False):
                                    os.environ["KCPP_DEVICE_LOSS_RECOVERY_RETRY"] = "1"
                                else:
                                    os.environ.pop("KCPP_DEVICE_LOSS_RECOVERY_RETRY", None)
                                kcpp_instance = multiprocessing.Process(target=kcpp_main_process,kwargs={"launch_args": args, "g_memory": global_memory, "gui_launcher": False})
                                kcpp_instance.daemon = True
                                kcpp_instance.start()
                                global_memory["restart_target"] = ""
                                if (restart_override_base_config and restart_override_base_config!=""):
                                    global_memory["base_config"] = restart_override_base_config
                                else:
                                    global_memory["base_config"] = ""
                                global_memory["restart_override_base_config"] = ""
                                global_memory["current_model"] = restart_target
                                time.sleep(3)
                    else:
                        time.sleep(0.2)
                except (KeyboardInterrupt,SystemExit):
                    break
            if global_memory["input_to_exit"]:
                print("===")
                print("Press ENTER key to exit.", flush=True)
                input()


def mk_lora_info(imgloras, multipliers):
    first_multiplier = multipliers[0] if len(multipliers) > 0 else 1.
    lora_files = []
    lora_dirs = []
    # identify files and dirs
    for i, lora_path in enumerate(imgloras):
        multiplier = multipliers[i] if i < len(multipliers) else first_multiplier
        if os.path.isfile(lora_path):
            lora_files.append(('', lora_path, multiplier))
        elif os.path.isdir(lora_path):
            lora_dirs.append(lora_path)
        elif os.path.exists(lora_path):
            print(f"Unexpected file type for SD LORA model file {lora_path}")
        else:
            print(f"Missing SD LORA model file {lora_path}...")
    # scan all dirs
    for lora_dir in lora_dirs:
        print(f'Scanning {lora_dir} for LoRAs...')
        files = scan_directory(lora_dir, ('.safetensors', '.gguf'), 1)
        print(f'  found {len(files)} files under {lora_dir}')
        for file in files:
            lora_files.append((lora_dir, file, 0.0))
    # dedup and map all files
    unique_lora_names = set()
    lora_fullmap = {}
    for i, (lora_dir, lora_path, multiplier) in enumerate(lora_files):
        if lora_dir:
            # lora_path is relative: we can show it on the interface and accept it
            lora_fullpath = os.path.join(lora_dir, lora_path)
            # NOTE: we are including the relative directory on the short name
            lora_file = lora_path
            preloaded = False
        else:
            lora_fullpath = lora_path
            # we don't know which portion of the path we can show, so omit it
            lora_file = os.path.basename(lora_path)
            preloaded = True
        lora_fullpath = os.path.abspath(lora_fullpath)
        # dedup paths (e.g. preloaded and on directory)
        info = lora_fullmap.get(lora_fullpath)
        if info:
            info["multiplier"] += multiplier
            if multiplier == 0.0 and 'fixed' in info:
                # allow changes if we see this lora again with weight 0
                del info['fixed']
            continue
        lora_name, lora_ext = os.path.splitext(lora_file)
        # ensure unique names
        i = 1
        lora_uname = lora_name
        while lora_uname in unique_lora_names:
            i += 1
            lora_uname = lora_name + '_' + str(i)
        unique_lora_names.add(lora_uname)
        lora_upath = lora_uname + lora_ext
        lora_entry = {
            'fullpath': lora_fullpath,  # where it is on disk
            'name': lora_uname,         # 'name' in api field and <lora:name:multiplier>
            'path': lora_upath,         # 'path' in api field (relative), + extension
            'multiplier': multiplier,   # preload multiplier
        }
        if preloaded:
            lora_entry['preloaded'] = preloaded
        if multiplier != 0.0 and imglora_initial_fixed:
            lora_entry['fixed'] = True
        lora_fullmap[lora_fullpath] = lora_entry
    # build the runtime tables
    preloaded_table = []
    lora_path_map = {}
    lora_name_map = {}
    for lora_entry in lora_fullmap.values():
        if not lora_entry.get("fixed"):  # only map LoRAs that can be changed
            lora_path_map[lora_entry["path"]] = lora_entry
            lora_name_map[lora_entry["name"]] = lora_entry["path"]
        if lora_entry.get("preloaded"):
            preloaded_table.append(lora_entry)
    return preloaded_table, lora_path_map, lora_name_map

autoswap_model_fields = {
    "text": ["model", "model_param", "lora", "mmproj", "draftmodel"],
    "stt": ["transcribemodel", "transcribealigner"],
    "tts": ["ttsmodel", "ttswavtokenizer"],
    "embed": ["embeddingsmodel"],
    "music": ["musicllm", "musicembeddings", "musicdiffusion", "musicvae"],
    "image": ["sdmodel", "sdllm", "sdclip1", "sdclip2", "sdphotomaker", "sdupscaler", "sdvae", "sdaudiovae", "sdlora"],
}

autoswap_primary_fields = {
    "text": ["model", "model_param"],
    "stt": ["transcribemodel"],
    "tts": ["ttsmodel"],
    "embed": ["embeddingsmodel"],
    "music": ["musicllm", "musicdiffusion"],
    "image": ["sdmodel"],
}

def getAutoswapModelTypes(args):
    result = []
    for model_type, fields in autoswap_primary_fields.items():
        if any(getattr(args, field, None) for field in fields):
            result.append(model_type)
    return result

def getAutoswapModelSize(args, model_type):
    """Return the combined on-disk size for a model family, or None if unknown."""
    paths = set()
    for field in autoswap_model_fields[model_type]:
        value = getattr(args, field, None)
        values = value if isinstance(value, (list, tuple)) else [value]
        for path in values:
            if isinstance(path, str) and path:
                fullpath = os.path.abspath(path)
                if os.path.isfile(fullpath):
                    paths.add(os.path.normcase(fullpath))
                elif os.path.isdir(fullpath) and field not in autoswap_primary_fields[model_type]:
                    for root, _, filenames in os.walk(fullpath):
                        for filename in filenames:
                            paths.add(os.path.normcase(os.path.join(root, filename)))
                else:
                    return None
    if not paths:
        return None
    try:
        return sum(os.path.getsize(path) for path in paths)
    except OSError:
        return None

def disableSwappedFieldsInConfig(args, swapReqType):
    threshold_mb = max(0, getattr(args, "autoswapthreshold", default_autoswap_threshold))
    threshold_bytes = threshold_mb * 1024 * 1024
    configured_types = getAutoswapModelTypes(args)
    keep_types = set()

    if swapReqType != "nomodel":
        if swapReqType in configured_types:
            keep_types.add(swapReqType)
        for model_type in configured_types:
            model_size = getAutoswapModelSize(args, model_type)
            if model_size is not None and model_size <= threshold_bytes:
                keep_types.add(model_type)

    print(f"Swapping to type: {swapReqType}; resident types: {', '.join(sorted(keep_types)) or 'none'} (threshold {threshold_mb} MB)")
    for model_type, fields in autoswap_model_fields.items():
        if model_type not in keep_types:
            for field in fields:
                setattr(args, field, "")


def kcpp_main_process(launch_args, g_memory=None, gui_launcher=False):
    global embedded_kailite, embedded_kcpp_docs, embedded_kcpp_sdui, embedded_kailite_gz, embedded_kcpp_docs_gz, embedded_kcpp_sdui_gz, embedded_lcpp_ui_gz, embedded_musicui, embedded_musicui_gz, start_time, exitcounter, global_memory, using_gui_launcher
    global libname, args, friendlymodelname, friendlysdmodelname, fullsdmodelpath, password, fullwhispermodelpath, ttsmodelpath, embeddingsmodelpath, musicdiffusionmodelpath, musicllmmodelpath, friendlyembeddingsmodelname, has_audio_support, has_vision_support, cached_chat_template, cached_jinja_kwargs, cached_sd_info, preloaded_custom_jinja, device_loss_recovery_retry_active

    start_server = True

    args = launch_args
    args.gendefaults = get_reasoning_defaults(vars(args))
    global_memory = g_memory
    if global_memory is not None:
        global_memory["active_requests"] = 0
    device_loss_recovery_retry_active = os.environ.get("KCPP_DEVICE_LOSS_RECOVERY_RETRY", "0").strip().lower() in ("1", "true", "yes", "on")
    try:
        device_loss_recovery_retry_active = device_loss_recovery_retry_active or bool(global_memory.get("device_loss_recovery_retry", False))
    except Exception:
        pass
    inherited_recovery_setting = os.environ.get("KCPP_DEVICE_LOSS_RECOVERY", "0").strip().lower() in ("1", "true", "yes", "on")
    try:
        inherited_recovery_setting = inherited_recovery_setting or bool(global_memory.get("device_loss_recovery_enabled", False))
    except Exception:
        pass
    _device_loss_recovery_set_enabled(inherited_recovery_setting)
    _device_loss_recovery_start_worker()
    using_gui_launcher = gui_launcher
    start_time = time.time()

    if args.model_param and (args.prompt and not args.cli) and not args.benchmark and not (args.debugmode >= 1):
        suppress_stdout()


    global autoswapmode, textName, sttName, ttsName, embedName, musicName, imageName, mmprojName
    autoswapmode = False
    textName = None
    mmprojName = None
    sttName = None
    ttsName = None
    embedName = None
    musicName = None
    imageName = None
    if args.autoswapmode is not None and args.autoswapmode:
        autoswapmode = True
        global_memory["autoswapmode"] = True
        if args.model_param and args.model_param!="":
            tempName = os.path.basename(os.path.abspath(args.model_param))
            tempName = os.path.splitext(tempName)[0]
            textName = "koboldcpp/" + sanitize_string(tempName)
            if args.mmproj and args.mmproj!="": # multimodal vision and audio support is assumed to work with mmproj - this may be incorrect!
                tempName = os.path.basename(os.path.abspath(args.mmproj))
                tempName = os.path.splitext(tempName)[0]
                mmprojName = sanitize_string(tempName)
        if args.transcribemodel and args.transcribemodel!="":
            tempName = os.path.basename(os.path.abspath(args.transcribemodel))
            tempName = os.path.splitext(tempName)[0]
            sttName = sanitize_string(tempName)
        if args.ttsmodel and args.ttsmodel!="":
            tempName = os.path.basename(os.path.abspath(args.ttsmodel))
            tempName = os.path.splitext(tempName)[0]
            ttsName = sanitize_string(tempName)
        if args.embeddingsmodel and args.embeddingsmodel!="":
            tempName = os.path.basename(os.path.abspath(args.embeddingsmodel))
            tempName = os.path.splitext(tempName)[0]
            embedName = sanitize_string(tempName)
        if args.musicdiffusion and args.musicdiffusion!="":
            tempName = os.path.basename(os.path.abspath(args.musicdiffusion))
            tempName = os.path.splitext(tempName)[0]
            musicName = sanitize_string(tempName)
        if args.sdmodel and args.sdmodel!="":
            tempName = os.path.basename(os.path.abspath(args.sdmodel))
            tempName = os.path.splitext(tempName)[0]
            imageName = sanitize_string(tempName)
        if global_memory["swapReqType"] is not None:
            disableSwappedFieldsInConfig(args, global_memory["swapReqType"])
        else:
            global_memory["swapReqType"] = "nomodel"
            setattr(args, "nomodel", True)
            disableSwappedFieldsInConfig(args, "nomodel")
    else:
        global_memory["autoswapmode"] = False

    if args.model_param and (args.benchmark or args.prompt or args.cli) and not (args.cli and args.agent):
        start_server = False

    args.sdlora = sanitize_lora_list(args.sdlora)
    args.sdloramult = sanitize_lora_multipliers(args.sdloramult)

    #try to read story if provided
    if args.preloadstory:
        global preloaded_story
        canload = False
        if isinstance(args.preloadstory, str) and os.path.exists(args.preloadstory):
            print(f"Preloading saved story {args.preloadstory} into server...")
            with open(args.preloadstory, mode='rb') as f:
                preloaded_story = f.read()
                canload = True
        elif isinstance(args.preloadstory, str):
            print("Preloading saved story as JSON into server...")
            try:
                import ast
                parsed = ast.literal_eval(args.preloadstory)
                preloaded_story = json.dumps(parsed).encode()
                canload = True
            except Exception as ex:
                print(ex)
        elif isinstance(args.preloadstory, dict):
            try:
                preloaded_story = json.dumps(args.preloadstory).encode()
                canload = True
            except Exception as ex:
                print(ex)
        if canload:
            print("Saved story preloaded.")
        else:
            print("Warning: Saved story file invalid or not found. No story will be preloaded into server.")

    # try to read chat completions adapter
    if args.chatcompletionsadapter:
        global chatcompl_adapter, chatcompl_adapter_list
        ccadapter_path = None
        canload = False
        adapt_dir = os.path.join(getdirpath(), 'kcpp_adapters')
        adapt_dir = adapt_dir if os.path.isdir(adapt_dir) else None
        if isinstance(args.chatcompletionsadapter, str) and os.path.exists(args.chatcompletionsadapter):
            ccadapter_path = os.path.abspath(args.chatcompletionsadapter)
        elif isinstance(args.chatcompletionsadapter, str) and adapt_dir:
            filename = args.chatcompletionsadapter
            if not filename.endswith(".json"):
                filename += ".json"
            #strip to just the filename
            filename = os.path.basename(filename)
            # Case-insensitive match inside adapt_dir
            matched = None
            if adapt_dir:
                for f in os.listdir(adapt_dir):
                    if f.lower().strip() == filename.lower().strip():
                        matched = os.path.join(adapt_dir, f)
                        break
            if matched and os.path.exists(matched):
                ccadapter_path = os.path.abspath(matched)
        if ccadapter_path:
            print(f"Loading Chat Completions Adapter: {ccadapter_path}")
            with open(ccadapter_path, 'r', encoding='utf-8', errors='replace') as f:
                chatcompl_adapter = json.load(f)
                canload = True
        else:
            if isinstance(args.chatcompletionsadapter, str) and args.chatcompletionsadapter!="":
                try:
                    import ast
                    parsed = ast.literal_eval(args.chatcompletionsadapter)
                    chatcompl_adapter = json.loads(json.dumps(parsed))
                    canload = True
                except Exception as ex:
                    print(ex)
            elif isinstance(args.chatcompletionsadapter, dict):
                try:
                    chatcompl_adapter = json.loads(json.dumps(args.chatcompletionsadapter))
                    canload = True
                except Exception as ex:
                    print(ex)
        if canload:
            print("Chat Completions Adapter Loaded")
        else:
            print("Warning: Chat Completions Adapter invalid or not found.")
        if (chatcompl_adapter is not None and isinstance(chatcompl_adapter, list)):
            chatcompl_adapter_list = chatcompl_adapter
            chatcompl_adapter = None

    # handle model downloads if needed
    if args.model_param and args.model_param!="":
        dlfile = download_model_from_url(args.model_param,[".gguf",".bin", ".ggml"],min_file_size=500000,handle_multipart=True)
        if dlfile:
            args.model_param = dlfile
        if args.model and isinstance(args.model, list) and len(args.model)>1: #handle multi file downloading
            for extramodel in args.model[1:]:
                download_model_from_url(extramodel,[".gguf",".bin", ".ggml"],min_file_size=500000)
    if args.sdmodel and args.sdmodel!="":
        dlfile = download_model_from_url(args.sdmodel,[".gguf",".safetensors"],min_file_size=500000)
        if dlfile:
            args.sdmodel = dlfile
    if args.sdllm and args.sdllm!="":
        dlfile = download_model_from_url(args.sdllm,[".gguf",".safetensors"],min_file_size=500000)
        if dlfile:
            args.sdllm = dlfile
    if args.sdclip1 and args.sdclip1!="":
        dlfile = download_model_from_url(args.sdclip1,[".gguf",".safetensors"],min_file_size=500000)
        if dlfile:
            args.sdclip1 = dlfile
    if args.sdclip2 and args.sdclip2!="":
        dlfile = download_model_from_url(args.sdclip2,[".gguf",".safetensors"],min_file_size=500000)
        if dlfile:
            args.sdclip2 = dlfile
    if args.sdphotomaker and args.sdphotomaker!="":
        dlfile = download_model_from_url(args.sdphotomaker,[".gguf",".safetensors"],min_file_size=500000)
        if dlfile:
            args.sdphotomaker = dlfile
    if args.sdupscaler and args.sdupscaler!="":
        dlfile = download_model_from_url(args.sdupscaler,[".gguf",".safetensors",".pth"],min_file_size=500000)
        if dlfile:
            args.sdupscaler = dlfile
    if args.sdvae and args.sdvae!="":
        dlfile = download_model_from_url(args.sdvae,[".gguf",".safetensors"],min_file_size=500000)
        if dlfile:
            args.sdvae = dlfile
    if args.sdaudiovae and args.sdaudiovae!="":
        dlfile = download_model_from_url(args.sdaudiovae,[".gguf",".safetensors"],min_file_size=500000)
        if dlfile:
            args.sdaudiovae = dlfile
    if args.sdlora and len(args.sdlora)>0:
        for i in range(0,len(args.sdlora)):
            dlfile = download_model_from_url(args.sdlora[i],[".gguf",".safetensors"],min_file_size=500000)
            if dlfile:
                args.sdlora[i] = dlfile
    if args.mmproj and args.mmproj!="":
        dlfile = download_model_from_url(args.mmproj,[".gguf"],min_file_size=500000)
        if dlfile:
            args.mmproj = dlfile
    if args.transcribemodel and args.transcribemodel!="":
        dlfile = download_model_from_url(args.transcribemodel,[".gguf",".bin"],min_file_size=500000)
        if dlfile:
            args.transcribemodel = dlfile
    if args.transcribealigner and args.transcribealigner!="":
        dlfile = download_model_from_url(args.transcribealigner,[".gguf"],min_file_size=500000)
        if dlfile:
            args.transcribealigner = dlfile
    if args.draftmodel and args.draftmodel!="":
        dlfile = download_model_from_url(args.draftmodel,[".gguf"],min_file_size=500000)
        if dlfile:
            args.draftmodel = dlfile
    if args.ttsmodel and args.ttsmodel!="":
        dlfile = download_model_from_url(args.ttsmodel,[".gguf"],min_file_size=500000)
        if dlfile:
            args.ttsmodel = dlfile
    if args.ttswavtokenizer and args.ttswavtokenizer!="":
        dlfile = download_model_from_url(args.ttswavtokenizer,[".gguf"],min_file_size=500000)
        if dlfile:
            args.ttswavtokenizer = dlfile
    if args.embeddingsmodel and args.embeddingsmodel!="":
        dlfile = download_model_from_url(args.embeddingsmodel,[".gguf"],min_file_size=500000)
        if dlfile:
            args.embeddingsmodel = dlfile

    if args.musicllm and args.musicllm!="":
        dlfile = download_model_from_url(args.musicllm,[".gguf"],min_file_size=500000)
        if dlfile:
            args.musicllm = dlfile
    if args.musicembeddings and args.musicembeddings!="":
        dlfile = download_model_from_url(args.musicembeddings,[".gguf"],min_file_size=500000)
        if dlfile:
            args.musicembeddings = dlfile
    if args.musicdiffusion and args.musicdiffusion!="":
        dlfile = download_model_from_url(args.musicdiffusion,[".gguf"],min_file_size=500000)
        if dlfile:
            args.musicdiffusion = dlfile
    if args.musicvae and args.musicvae!="":
        dlfile = download_model_from_url(args.musicvae,[".gguf"],min_file_size=500000)
        if dlfile:
            args.musicvae = dlfile
    if args.mcpfile and args.mcpfile!="":
        dlfile = download_model_from_url(args.mcpfile,[".json"],min_file_size=64)
        if dlfile:
            args.mcpfile = dlfile
    if args.jinjatemplate and args.jinjatemplate!="":
        dlfile = download_model_from_url(args.jinjatemplate,[".jinja"],min_file_size=64)
        if dlfile:
            args.jinjatemplate = dlfile

    if args.jinjatemplate and os.path.exists(args.jinjatemplate):
        try:
            print(f"Using custom Jinja template: {args.jinjatemplate}")
            with open(args.jinjatemplate, 'r', encoding='utf-8', errors='ignore') as f:
                preloaded_custom_jinja = f.read()
        except Exception as e:
            print(f"Error loading jinja templat: {e}")
            preloaded_custom_jinja = ""

    # sanitize and replace the default vanity name. remember me....
    if args.model_param and args.model_param!="":
        newmdldisplayname = os.path.basename(args.model_param)
        newmdldisplayname = os.path.splitext(newmdldisplayname)[0]
        friendlymodelname = "koboldcpp/" + sanitize_string(newmdldisplayname)

    # horde worker settings
    global maxhordelen, maxhordectx, showdebug, has_multiplayer, savedata_obj
    if args.hordemodelname and args.hordemodelname!="":
        friendlymodelname = args.hordemodelname
        if args.debugmode == 1 or args.gendefaults:
            friendlymodelname = "debug-" + friendlymodelname
        if not friendlymodelname.startswith("koboldcpp/"):
            friendlymodelname = "koboldcpp/" + friendlymodelname
    if (args.hordemodelname and args.hordemodelname!="") or (args.hordeworkername and args.hordeworkername!="") or (args.hordekey and args.hordekey!=""):
        if args.debugmode == 0:
            args.debugmode = -1
    if args.hordegenlen and args.hordegenlen > 0:
        maxhordelen = int(args.hordegenlen)
    if args.hordemaxctx and args.hordemaxctx >= 0:
        maxhordectx = int(args.hordemaxctx)

    if args.debugmode != 1:
        showdebug = False
    else:
        showdebug = True

    if args.multiplayer:
        has_multiplayer = True

    if args.savedatafile and isinstance(args.savedatafile, str):
        filepath = os.path.abspath(args.savedatafile)  # Ensure it's an absolute path
        if not filepath.lower().endswith(".jsondb"):
            filepath += ".jsondb"
            args.savedatafile += ".jsondb"
        try:
            with open(filepath, 'r+', encoding='utf-8', errors='ignore') as f:
                loaded = json.load(f)
                savedata_obj = loaded
                print(f"Loaded existing savedatafile at '{filepath}'.")
        except FileNotFoundError:
            try:
                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                with open(filepath, 'w+', encoding='utf-8', errors='ignore') as f:
                    savedata_obj = {}
                    print(f"File '{filepath}' did not exist. Created new savedatafile.")
                    json.dump(savedata_obj, f)
            except Exception as e:
                print(f"Failed to create savedatafile '{filepath}': {e}")
        except Exception as e:
            print(f"Failed to access savedatafile '{filepath}': {e}")

    if args.highpriority:
        print("Setting process to Higher Priority - Use Caution")
        try:
            import psutil
            os_used = sys.platform
            process = psutil.Process(os.getpid())  # Set high priority for the python script for the CPU
            oldprio = process.nice()
            if os.name == 'nt':  # Windows (either 32-bit or 64-bit)
                process.nice(psutil.REALTIME_PRIORITY_CLASS)
                print("High Priority for Windows Set: " + str(oldprio) + " to " + str(process.nice()))
            elif os_used == "linux":  # linux
                process.nice(-18)
                print("High Priority for Linux Set: " + str(oldprio) + " to " + str(process.nice()))
            else:  # MAC OS X or other
                process.nice(-18)
                print("High Priority for Other OS Set :" + str(oldprio) + " to " + str(process.nice()))
        except Exception as ex:
             print("Error, Could not change process priority: " + str(ex))

    if args.contextsize:
        global maxctx
        maxctx = args.contextsize

    args.defaultgenamt = max(64, min(args.defaultgenamt, 32768))
    args.defaultgenamt = min(args.defaultgenamt, maxctx / 2)

    #this uses the true port instead of the displayport, because we dont want to shut down a router
    if start_server and args.singleinstance and is_port_in_use(args.port):
        try:
            print(f"Warning: Port {args.port} already appears to be in use by another program.")
            print(f"Attempting to request shutdown of previous instance on port {args.port}...")
            shutdownreq = make_url_request(f'http://localhost:{args.port}/api/extra/shutdown',{},timeout=5)
            shutdownok = (shutdownreq and "success" in shutdownreq and shutdownreq["success"] is True)
            time.sleep(2)
            print("Shutdown existing successful!" if shutdownok else "Shutdown existing failed!")
            time.sleep(1)
        except Exception:
            pass

    if args.nocertify:
        import ssl
        global nocertify
        nocertify = True
        ssl._create_default_https_context = ssl._create_unverified_context

    if args.usecpu and sys.platform!="darwin" and args.rpcmode!="connect":
        args.gpulayers = 0
        args.autofit = False

    if args.gpulayers:
        if args.autofit:
            args.gpulayers = -1
        shouldavoidgpu = args.usecpu
        if not shouldavoidgpu and args.gpulayers==-1 and sys.platform=="darwin" and args.model_param and os.path.exists(args.model_param):
            print("MacOS detected: Auto GPU layers set to maximum")
            args.gpulayers = 200
        elif not shouldavoidgpu:
            if (args.usecuda is None) and (args.usevulkan is None):
                print("No GPU or CPU backend was selected. Trying to assign one for you automatically...")
                auto_set_backend_cli()
            if MaxMemory[0] == 0: #try to get gpu vram for cuda if not picked yet
                fetch_gpu_properties(True,True)
            if args.autofit:
                print("Forced autofit is selected; moecpu, ffncpu and overridetensors will be ignored.")
                args.overridetensors = ""
                args.moecpu = 0
                args.ffncpu = 0
            if args.gpulayers==-1 and args.model_param and os.path.exists(args.model_param):
                if (not args.usecpu) and ((args.usecuda is not None) or (args.usevulkan is not None) or sys.platform=="darwin"):
                    if MaxMemory[0] > 0:
                        extract_modelfile_params(args.model_param,args.sdmodel,args.transcribemodel,args.transcribealigner,args.mmproj,args.draftmodel,args.ttsmodel if args.ttsgpu else "",args.embeddingsmodel if args.embeddingsgpu else "", args.musicllm, args.musicdiffusion, args.musicvae)
                        layeramt = autoset_gpu_layers(args.contextsize,args.sdquant,args.batchsize,args.musiclowvram)
                        print(f"Auto Recommended GPU Layers: {layeramt}")
                        args.gpulayers = layeramt
                    else:
                        print("Unable to detect VRAM, but autofit may still be used if applicable.")
                        args.gpulayers = 0
                    # also enable autofit also if permissible
                    if not args.autofit and not args.tensor_split and not args.overridetensors and not args.moecpu and not args.ffncpu:
                        args.autofit = True
                        args.autofitpadding = default_autofit_padding
                        print("GPU layers is default: Will enable AutoFit for increased estimation accuracy.")
                else:
                    print("No GPU backend found, or could not automatically determine GPU layers. You may prefer to set layers manually.")
                    args.gpulayers = 0

    if args.threads <= 0:
        args.threads = get_default_threads()
        print(f"Auto Set Threads: {args.threads}")

    print(f"System: {platform.system()} {platform.version()} {platform.machine()} {platform.processor()}")
    if MaxMemory[0]>0:
        print(f"Detected Available GPU Memory: {int(MaxMemory[0]/1024/1024)} MB")
    else:
        print("Unable to determine GPU Memory")
    try:
        import psutil
        vmem = psutil.virtual_memory()
        print(f"Detected Available RAM: {int(vmem.available/1024/1024)} MB")
    except Exception:
        print("Unable to determine available RAM")

    init_library() # Note: if blas does not exist and is enabled, program will crash.
    if _device_loss_recovery_supported():
        _device_loss_recovery_install_log_monitors()
    print("==========")
    time.sleep(1)

    if args.password and args.password!="":
        password = args.password.strip()

    safe_args = argparse.Namespace(**vars(args))
    for secret_key in ("password", "adminpassword", "hordekey", "beavernetkey", "agent_api_key"):
        if getattr(safe_args, secret_key, None):
            setattr(safe_args, secret_key, "***")
    print(safe_args)
    print("==========")

    #if RPC Host mode is specified
    if args.rpcmode=="host":
        rpc_endpt = f"{args.rpchost}:{args.rpcport}"
        rpc_devices = args.rpcdevice
        rpc_cache_dir = prepare_rpc_cache_dir(args.rpccache)
        print(f"Initialize RPC server as host mode at {rpc_endpt}.")
        handle.launch_rpc_server(rpc_endpt.encode("UTF-8"),rpc_devices.encode("UTF-8"),rpc_cache_dir.encode("UTF-8"))
        time.sleep(1)
        return

    #handle loading text model
    if args.model_param:
        if not os.path.exists(args.model_param):
            if args.ignoremissing:
                print(f"Ignoring missing model file: {args.model_param}")
                args.model_param = None
            else:
                exitcounter = 999
                exit_with_error(2,f"Cannot find text model file: {args.model_param}")

        if args.lora and args.lora[0]!="":
            if not os.path.exists(args.lora[0]):
                if args.ignoremissing:
                    print(f"Ignoring missing lora file: {args.lora[0]}")
                    args.lora = None
                else:
                    exitcounter = 999
                    exit_with_error(2,f"Cannot find lora file: {args.lora[0]}")
            else:
                args.lora[0] = os.path.abspath(args.lora[0])
                if len(args.lora) > 1:
                    if not os.path.exists(args.lora[1]):
                        if args.ignoremissing:
                            print(f"Ignoring missing lora base: {args.lora[1]}")
                            args.lora = None
                        else:
                            exitcounter = 999
                            exit_with_error(2,f"Cannot find lora base: {args.lora[1]}")

                    else:
                        args.lora[1] = os.path.abspath(args.lora[1])

        if args.mmproj and args.mmproj!="":
            if not os.path.exists(args.mmproj):
                if args.ignoremissing:
                    print(f"Ignoring missing mmproj file: {args.mmproj}")
                    args.mmproj = None
                else:
                    exitcounter = 999
                    exit_with_error(2,f"Cannot find mmproj file: {args.mmproj}")
            else:
                args.mmproj = os.path.abspath(args.mmproj)

        if not args.blasthreads or args.blasthreads <= 0:
            args.blasthreads = args.threads

        modelname = os.path.abspath(args.model_param)

        # Flush stdout for win32 issue with regards to piping in terminals,
        # especially before handing over to C++ context.
        print(f"Loading Text Model: {modelname}", flush=True)
        if not modelname.endswith(".bin") and not modelname.endswith(".gguf"):
            print("WARNING: Selected Text Model does not seem to be a GGUF file! Are you sure you picked the right file?")
        load_error_device_lost = False
        try:
            loadok = load_model(modelname)
        except Exception as load_error:
            load_error_device_lost = _is_vulkan_device_lost_error(load_error)
            _device_loss_recovery_schedule(load_error)
            recovery_enabled = _device_loss_recovery_status_payload().get("enabled") and _device_loss_recovery_supported()
            if not (recovery_enabled and (load_error_device_lost or device_loss_recovery_retry_active)):
                raise
            loadok = False
            print(f"[Device Recovery] Model initialization raised {type(load_error).__name__}: {load_error}")
        print("Load Text Model OK: " + str(loadok))
        if not loadok:
            recovery_enabled = _device_loss_recovery_status_payload().get("enabled") and _device_loss_recovery_supported()
            if recovery_enabled and (load_error_device_lost or device_loss_recovery_retry_active):
                friendlymodelname = "inactive"
                _device_loss_recovery_schedule("Vulkan model reinitialization did not succeed; waiting for the next one-minute device scan/reload attempt.", force=True)
                print("[Device Recovery] Keeping the API online without a loaded text model; Vulkan device/model initialization will be retried every 60 seconds.", flush=True)
            else:
                exitcounter = 999
                exit_with_error(3,"Could not load text model: " + modelname)

        if loadok:
            # A successful model load completes any prior recovery attempt.
            device_loss_recovery_retry_active = False
            os.environ.pop("KCPP_DEVICE_LOSS_RECOVERY_RETRY", None)
            try:
                if global_memory is not None:
                    global_memory["device_loss_recovery_retry"] = False
            except Exception:
                pass
        if loadok and _device_loss_recovery_status_payload().get("enabled"):
            with device_loss_recovery_lock:
                device_loss_recovery_state.update({
                    "status": "armed",
                    "message": "Vulkan model loaded. Automatic device-loss recovery is armed.",
                    "pending": False,
                    "next_attempt_at": None,
                })
        if loadok and args.mmproj and args.mmproj!="": # multimodal vision and audio support is only known at runtime
            has_audio_support = handle.has_audio_support()
            has_vision_support = handle.has_vision_support()
        else:
            has_audio_support = False
            has_vision_support = False

        # The chat completions adapter is a list that needs derivation from chat templates
        # Try to derive chat completions adapter from chat template, now that we have the model loaded
        if args.model_param and loadok:
            ctbytes = handle.get_chat_template()
            cached_chat_template = ctypes.string_at(ctbytes).decode("UTF-8","ignore")
            if cached_chat_template != "" and (chatcompl_adapter_list is not None and isinstance(chatcompl_adapter_list, list)):
                for entry in chatcompl_adapter_list:
                    if all(s in cached_chat_template for s in entry['search']):
                        print(f"Chat completion heuristic: {entry['name']}")
                        chatcompl_adapter = entry['adapter']
                        break
            cached_jinja_kwargs = None
            try:
                jinjakwargsstr = args.jinja_kwargs if args.jinja_kwargs else None
                if jinjakwargsstr and isinstance(jinjakwargsstr, str):
                    cached_jinja_kwargs = parse_json_object(jinjakwargsstr,"jinja_kwargs")
                    cached_jinja_kwargs = cached_jinja_kwargs if cached_jinja_kwargs else None
            except Exception:
                print("Jinja Kwargs not valid JSON dict!")
                pass

            if chatcompl_adapter is None:
                if cached_chat_template:
                    args.jinja = True
                    print("Chat template heuristics failed to identify chat completions format. Jinja will be used.")
                else:
                    print("Chat template heuristics failed to identify chat completions format. Alpaca will be used.")

    #handle loading image model
    if args.sdmodel and args.sdmodel!="":
        imgmodel = args.sdmodel
        if not imgmodel or not os.path.exists(imgmodel):
            if args.ignoremissing:
                print(f"Ignoring missing img model file: {imgmodel}")
                args.sdmodel = None
            else:
                exitcounter = 999
                exit_with_error(2,f"Cannot find image model file: {imgmodel}")
        else:
            imgvae = ""
            imgllm = ""
            imgclip1 = ""
            imgclip2 = ""
            imgphotomaker = ""
            imgupscaler = ""
            imgaudiovae = ""
            global imglora_preload, imglora_bypath, imglora_name2path
            imglora_preload, imglora_bypath, imglora_name2path = mk_lora_info(args.sdlora, args.sdloramult)
            if args.sdvae:
                if os.path.exists(args.sdvae):
                    imgvae = os.path.abspath(args.sdvae)
                else:
                    print("Missing SD VAE model file...")
            if args.sdaudiovae:
                if os.path.exists(args.sdaudiovae):
                    imgaudiovae = os.path.abspath(args.sdaudiovae)
                else:
                    print("Missing SD Audio VAE model file...")
            if args.sdllm:
                if os.path.exists(args.sdllm):
                    imgllm = os.path.abspath(args.sdllm)
                else:
                    print("Missing image LLM model file...")
            if args.sdclip1:
                if os.path.exists(args.sdclip1):
                    imgclip1 = os.path.abspath(args.sdclip1)
                else:
                    print("Missing SD Clip-1 model file...")
            if args.sdclip2:
                if os.path.exists(args.sdclip2):
                    imgclip2 = os.path.abspath(args.sdclip2)
                else:
                    print("Missing SD Clip-2 model file...")
            if args.sdphotomaker:
                if os.path.exists(args.sdphotomaker):
                    imgphotomaker = os.path.abspath(args.sdphotomaker)
                else:
                    print("Missing SD Photomaker model file...")
            if args.sdupscaler:
                if os.path.exists(args.sdupscaler):
                    imgupscaler = os.path.abspath(args.sdupscaler)
                else:
                    print("Missing SD Upscaler model file...")

            imgmodel = os.path.abspath(imgmodel)
            fullsdmodelpath = imgmodel
            friendlysdmodelname = os.path.basename(imgmodel)
            friendlysdmodelname = os.path.splitext(friendlysdmodelname)[0]
            friendlysdmodelname = sanitize_string(friendlysdmodelname)
            loadok = sd_load_model(imgmodel,imgvae,imgllm,imgclip1,imgclip2,imgphotomaker,imgupscaler,imgaudiovae)
            print("Load Image Model OK: " + str(loadok))
            if not loadok:
                exitcounter = 999
                exit_with_error(3,"Could not load image model: " + imgmodel)

    #handle audio transcription model
    if args.transcribealigner and not args.transcribemodel:
        if args.ignoremissing:
            print("Ignoring --transcribealigner because no --transcribemodel was specified.")
            args.transcribealigner = None
        else:
            exitcounter = 999
            exit_with_error(2,"--transcribealigner requires --transcribemodel.")
    if args.transcribemodel and args.transcribemodel!="":
        whispermodel = args.transcribemodel
        if not whispermodel or not os.path.exists(whispermodel):
            if args.ignoremissing:
                print(f"Ignoring missing transcription model file: {whispermodel}")
                args.transcribemodel = None
            else:
                exitcounter = 999
                exit_with_error(2,f"Cannot find transcription model file: {whispermodel}")
        else:
            whispermodel = os.path.abspath(whispermodel)
            fullwhispermodelpath = whispermodel
            alignermodel = args.transcribealigner
            if alignermodel and not os.path.exists(alignermodel):
                if args.ignoremissing:
                    print(f"Ignoring missing transcription aligner model file: {alignermodel}")
                    alignermodel = ""
                    args.transcribealigner = None
                else:
                    exitcounter = 999
                    exit_with_error(2,f"Cannot find transcription aligner model file: {alignermodel}")
            if alignermodel:
                alignermodel = os.path.abspath(alignermodel)
            loadok = whisper_load_model(whispermodel, alignermodel)
            print("Load Audio Transcription Model OK: " + str(loadok))
            if not loadok:
                exitcounter = 999
                exit_with_error(3,"Could not load audio transcription model: " + whispermodel)

    #handle tts model
    if args.ttsmodel and args.ttsmodel!="":
        if not os.path.exists(args.ttsmodel) or (args.ttswavtokenizer and args.ttswavtokenizer!="" and not os.path.exists(args.ttswavtokenizer)):
            if args.ignoremissing:
                print("Ignoring missing TTS model files!")
                args.ttsmodel = None
                args.ttswavtokenizer = None
            else:
                exitcounter = 999
                exit_with_error(2,f"Cannot find tts model files: {args.ttsmodel} or {args.ttswavtokenizer}")
        else:
            ttsmodelpath = args.ttsmodel
            ttsmodelpath = os.path.abspath(ttsmodelpath)
            wavtokpath = args.ttswavtokenizer
            if wavtokpath:
                wavtokpath = os.path.abspath(wavtokpath)
            loadok = tts_load_model(ttsmodelpath,wavtokpath)
            print("Load TTS Model OK: " + str(loadok))
            if not loadok:
                exitcounter = 999
                exit_with_error(3,"Could not load TTS model!")

    #handle embeddings model
    if args.embeddingsmodel and args.embeddingsmodel!="":
        if not os.path.exists(args.embeddingsmodel):
            if args.ignoremissing:
                print("Ignoring missing embedding model files!")
                args.embeddingsmodel = None
            else:
                exitcounter = 999
                exit_with_error(2,f"Cannot find embeddings model files: {args.embeddingsmodel}")
        else:
            embeddingsmodelpath = args.embeddingsmodel
            embeddingsmodelpath = os.path.abspath(embeddingsmodelpath)
            loadok = embeddings_load_model(embeddingsmodelpath)
            print("Load Embeddings Model OK: " + str(loadok))
            friendlyembeddingsmodelname = os.path.basename(embeddingsmodelpath)
            friendlyembeddingsmodelname = os.path.splitext(friendlyembeddingsmodelname)[0]
            friendlyembeddingsmodelname = sanitize_string(friendlyembeddingsmodelname)
            if not loadok:
                exitcounter = 999
                exit_with_error(3,"Could not load Embeddings model!")

    #handle music model
    mu_has_llm = True if (args.musicllm and args.musicllm!="") else False
    mu_has_embed = True if  (args.musicembeddings and args.musicembeddings!="") else False
    mu_has_diff = True if (args.musicdiffusion and args.musicdiffusion!="") else False
    mu_has_vae = True if (args.musicvae and args.musicvae!="") else False
    if mu_has_llm or mu_has_embed or mu_has_diff or mu_has_vae:
        if mu_has_llm and not any([mu_has_embed, mu_has_diff, mu_has_vae]):
            if not os.path.exists(args.musicllm):
                if args.ignoremissing:
                    print("Ignoring missing Music LLM model file!")
                    args.musicllm = None
                else:
                    exitcounter = 999
                    exit_with_error(2, "Cannot find Music LLM model file!")
            else:
                musicllmpath = os.path.abspath(args.musicllm)
                loadok = music_load_model(musicllmpath, "", "", "")
                print("Load Music LLM Only OK: " + str(loadok))
                if not loadok:
                    exitcounter = 999
                    exit_with_error(3, "Could not load Music LLM model!")
        elif mu_has_llm and mu_has_vae and not mu_has_embed and not mu_has_diff:
            paths_to_check = [args.musicllm, args.musicvae]
            if not all(os.path.exists(p) for p in paths_to_check):
                if args.ignoremissing:
                    print("Ignoring missing YuE2 LLM/VAE model files!")
                    args.musicllm = None
                    args.musicvae = None
                else:
                    exitcounter = 999
                    exit_with_error(2, "Cannot find required YuE2 LLM/VAE model files!")
            else:
                musicllmpath = os.path.abspath(args.musicllm)
                musicvaepath = os.path.abspath(args.musicvae)
                loadok = music_load_model(musicllmpath, "", "", musicvaepath)
                print("Load YuE2 Music Models OK: " + str(loadok))
                if not loadok:
                    exitcounter = 999
                    exit_with_error(3, "Could not load YuE2 music models!")
        elif mu_has_diff:
            if not (mu_has_embed and mu_has_vae):
                exitcounter = 999
                exit_with_error(2,"Invalid config: Music Diffusion requires Music embedding and Music VAE models!")

            paths_to_check = [args.musicdiffusion,args.musicembeddings,args.musicvae]
            if mu_has_llm:
                paths_to_check.append(args.musicllm)

            if not all(os.path.exists(p) for p in paths_to_check):
                if args.ignoremissing:
                    print("Ignoring missing Music model files!")
                    args.musicllm = None
                    args.musicembeddings = None
                    args.musicdiffusion = None
                    args.musicvae = None
                else:
                    exitcounter = 999
                    exit_with_error(2,"Cannot find required music diffusion/embedding/VAE model files!")
            else:
                musicdiffusionmodelpath = os.path.abspath(args.musicdiffusion)
                musicembedpath = os.path.abspath(args.musicembeddings)
                musicvaepath = os.path.abspath(args.musicvae)
                musicllmpath = os.path.abspath(args.musicllm) if mu_has_llm else ""
                loadok = music_load_model(musicllmpath,musicembedpath,musicdiffusionmodelpath,musicvaepath)
                print("Load Music Models OK: " + str(loadok))
                if not loadok:
                    exitcounter = 999
                    exit_with_error(3, "Could not load Music models!")
        else:
            exitcounter = 999
            exit_with_error(2, "Invalid config: Music embedding and Music VAE models require a Music Diffusion model!")

    #load embedded lite
    embddir = os.path.join(os.path.abspath(os.path.dirname(os.path.realpath(__file__))),"embd_res")
    try:
        with open(os.path.join(embddir, "klite.embd"), mode='rb') as f:
            embedded_kailite = f.read()
            # patch it with extra stuff
            patches = [{"find":"Sorry, KoboldAI Lite requires Javascript to function.","replace":"Sorry, KoboldAI Lite requires Javascript to function.<br>You can use <a class=\"color_blueurl\" href=\"/noscript\">KoboldCpp NoScript mode</a> instead."},
                       {"find":"var localflag = urlParams.get('local');","replace":"var localflag = true;"},
                       {"find":"<p id=\"tempgtloadtxt\">Loading...</p>","replace":"<p id=\"tempgtloadtxt\">Loading...<br>(If load fails, try <a class=\"color_blueurl\" href=\"/noscript\">KoboldCpp NoScript mode</a> instead, or adding /noscript at this url.)</p>"}]
            embedded_kailite = embedded_kailite.decode("UTF-8","ignore")
            for p in patches:
                if password and '/noscript' in p["replace"]:
                    continue
                embedded_kailite = embedded_kailite.replace(p["find"], p["replace"])
            embedded_kailite = embedded_kailite.encode()
            embedded_kailite_gz = gzip.compress(embedded_kailite)
            print("Embedded KoboldAI Lite loaded.")
    except Exception:
        print("Could not find KoboldAI Lite. Embedded KoboldAI Lite will not be available.")

    try:
        with open(os.path.join(embddir, "kcpp_docs.embd"), mode='rb') as f:
            embedded_kcpp_docs = f.read()
            embedded_kcpp_docs_gz = gzip.compress(embedded_kcpp_docs)
            print("Embedded API docs loaded.")
    except Exception:
        print("Could not find Embedded KoboldCpp API docs.")

    try:
        with open(os.path.join(embddir, "kcpp_sdui.embd"), mode='rb') as f:
            embedded_kcpp_sdui = f.read()
            embedded_kcpp_sdui_gz = gzip.compress(embedded_kcpp_sdui)
            if args.sdmodel:
                print("Embedded SDUI loaded.")
    except Exception:
        print("Could not find Embedded SDUI.")

    try:
        with open(os.path.join(embddir, "lcpp.gz.embd"), mode='rb') as f:
            embedded_lcpp_ui_gz = f.read()
            print("Llama.cpp UI loaded.")
    except Exception:
        print("Could not find Embedded llama.cpp UI.")

    try:
        with open(os.path.join(embddir, "kcpp_musicui.embd"), mode='rb') as f:
            embedded_musicui = f.read()
            embedded_musicui_gz = gzip.compress(embedded_musicui)
            if args.musicllm or args.musicdiffusion or args.ttsmodel or args.transcribemodel:
                print("Embedded MusicUI loaded.")
    except Exception:
        print("Could not find Embedded MusicUI.")

    # load all TTS audio files
    if args.ttsmodel or ttsName is not None:
        try:
            global voicebank, voice_transcript_cache, voicelist
            voicebank = {}
            voice_transcript_cache = {}
            voicecount = 0
            voicelist = []

            try:
                with open(os.path.join(embddir, "qwen3tts_voices_json.embd"), mode='r', encoding='utf-8', errors='ignore') as f:
                    vdict = json.load(f)
                    for key, value in vdict.items():
                        voicelist.append(key)
                        voicebank[key] = value
            except Exception:
                print("Could not find Embedded Qwen3TTS voices.")

            voicelist.append("random")
            voicebank["random"] = ""
            voicelist.append("instruct")
            voicebank["instruct"] = ""

            if args.ttsdir and os.path.isdir(args.ttsdir):
                for filename in os.listdir(args.ttsdir):
                    if filename.lower().endswith((".mp3", ".wav", ".flac")):
                        full_path = os.path.join(args.ttsdir, filename)
                        with open(full_path, "rb") as f:
                            encoded = base64.b64encode(f.read()).decode("utf-8")
                            voicebank[filename] = encoded
                            voicecount += 1
                            voicelist.append(os.path.basename(filename))
            print(f"Loaded {voicecount} TTS voices.")
        except Exception:
            print("Could not load TTS voices.")

    mcp_load_thread = None
    if args.mcpfile and isinstance(args.mcpfile, str):
        mcp_load_thread = threading.Thread(
            target=_run_initial_mcp_load, args=(args,), daemon=True
        )
        mcp_load_thread.start()
        time.sleep(0.2) # short delay to allow get_capabilities to work

    # print enabled modules
    caps = get_capabilities()
    enabledmlist = []
    disabledmlist = []
    apimlist = ["KoboldCppApi"]
    if "llm" in caps and caps["llm"]:
        apimlist.append("OpenAiApi")
        apimlist.append("OllamaApi")
        apimlist.append("AnthropicApi")
    if "txt2img" in caps and caps["txt2img"]:
        apimlist.append("A1111ForgeApi")
        apimlist.append("ComfyUiApi")
    if "transcribe" in caps and caps["transcribe"]:
        apimlist.append("WhisperTranscribeApi")
    if "tts" in caps and caps["tts"]:
        apimlist.append("XttsApi")
        apimlist.append("OpenAiSpeechApi")
    enabledmlist.append("TextGeneration") if "llm" in caps and caps["llm"] else disabledmlist.append("TextGeneration")
    enabledmlist.append("ImageGeneration") if "txt2img" in caps and caps["txt2img"] else disabledmlist.append("ImageGeneration")
    enabledmlist.append("VoiceRecognition") if "transcribe" in caps and caps["transcribe"] else disabledmlist.append("VoiceRecognition")
    enabledmlist.append("MultimodalVision") if "vision" in caps and caps["vision"] else disabledmlist.append("MultimodalVision")
    enabledmlist.append("MultimodalAudio") if "audio" in caps and caps["audio"] else disabledmlist.append("MultimodalAudio")
    enabledmlist.append("NetworkMultiplayer") if "multiplayer" in caps and caps["multiplayer"] else disabledmlist.append("NetworkMultiplayer")
    enabledmlist.append("ApiKeyPassword") if "protected" in caps and caps["protected"] else disabledmlist.append("ApiKeyPassword")
    enabledmlist.append("WebSearchProxy") if "websearch" in caps and caps["websearch"] else disabledmlist.append("WebSearchProxy")
    enabledmlist.append("TextToSpeech") if "tts" in caps and caps["tts"] else disabledmlist.append("TextToSpeech")
    enabledmlist.append("VectorEmbeddings") if "embeddings" in caps and caps["embeddings"] else disabledmlist.append("VectorEmbeddings")
    enabledmlist.append("AdminControl") if "admin" in caps and caps["admin"]!=0 else disabledmlist.append("AdminControl")
    enabledmlist.append("MCPBridge") if "mcp" in caps and caps["mcp"] else disabledmlist.append("MCPBridge")
    enabledmlist.append("MusicGen") if "music" in caps and caps["music"] else disabledmlist.append("MusicGen")
    enabledmlist.append("RouterMode") if "router" in caps and caps["router"] else disabledmlist.append("RouterMode")

    print(f"======\nActive Modules: {' '.join(enabledmlist)}")
    print(f"Inactive Modules: {' '.join(disabledmlist)}")
    if not args.cli:
        print(f"Enabled APIs: {' '.join(apimlist)}")

    global sslvalid
    sslvalid = create_server_ssl_context(args.ssl) is not None
    if sslvalid:
        print("SSL configuration is valid and will be used.")
    endpoint_url = ""
    remote_url = ""
    httpsaffix = ("https" if sslvalid else "http")
    displayedport = (args.port if not args.proxy_port else args.proxy_port)
    if args.host=="":
        endpoint_url = f"{httpsaffix}://localhost:{displayedport}"
    else:
        endpoint_url = f"{httpsaffix}://{args.host}:{displayedport}"

    if start_server:
        if global_memory is not None:
            global_memory["loadedReqTypes"] = getAutoswapModelTypes(args) if autoswapmode else []
        if not args.remotetunnel:
            if displayedport!=11434:
                print("Note: For third party Ollama API Emulation, you should set the port to 11434.")
            else:
                print("Ollama Emulation is now available at port 11434.")
            print(f"Starting Kobold API on port {displayedport} at {endpoint_url}/api/")
            print(f"Starting OpenAI Compatible API on port {displayedport} at {endpoint_url}/v1/")
            print(f"Starting llama.cpp secondary WebUI at {endpoint_url}/lcpp/")
            if args.sdmodel:
                print(f"StableUI is available at {endpoint_url}/sdui/")
            if args.musicdiffusion or args.musicllm or args.ttsmodel or args.transcribemodel:
                print(f"MusicUI is available at {endpoint_url}/musicui/")
        elif global_memory:
            val = global_memory["tunnel_url"]
            if val:
                endpoint_url = val
                remote_url = val
                print(f"Your remote Kobold API can be found at {endpoint_url}/api")
                print(f"Your remote OpenAI Compatible API can be found at {endpoint_url}/v1")
                print(f"Starting llama.cpp secondary WebUI at {endpoint_url}/lcpp/")
                if args.sdmodel:
                    print(f"StableUI is available at {endpoint_url}/sdui/")
                if args.musicdiffusion or args.musicllm or args.ttsmodel or args.transcribemodel:
                    print(f"MusicUI is available at {endpoint_url}/musicui/")
            global_memory["load_complete"] = True
        if args.launch:
            def launch_browser_thread():
                LaunchWebbrowser(endpoint_url,"--launch was set, but could not launch web browser automatically.")
            browser_thread = threading.Timer(2, launch_browser_thread) #2 second delay
            browser_thread.start()
        agent_base_url = None
        if args.agent:
            agent_host = args.host
            if agent_host in ("", "0.0.0.0", "::", "[::]"):
                agent_host = "127.0.0.1"
            elif ":" in agent_host and not agent_host.startswith("["):
                agent_host = f"[{agent_host}]"
            agent_base_url = f"{httpsaffix}://{agent_host}:{displayedport}/v1"

        horde_enabled = bool(args.hordekey and args.hordeworkername)
        beavernet_enabled = bool(args.beavernetkey)
        configured_worker_slots = max(1, int(args.parallelrequests or 1))
        batching_available = continuous_batching_python_eligible({}, 1) and handle.batch_generate_enabled()
        total_worker_slots = configured_worker_slots if batching_available else 1
        horde_worker_slots = total_worker_slots
        beavernet_worker_slots = total_worker_slots
        if horde_enabled and beavernet_enabled:
            beavernet_worker_slots = max(1, total_worker_slots // 2)
            horde_worker_slots = max(1, total_worker_slots - beavernet_worker_slots)
            print(f"Sharing {total_worker_slots} parallel request slot(s): Horde {horde_worker_slots}, BeaverNet {beavernet_worker_slots}.")

        if args.hordekey and args.hordekey!="":
            if args.hordeworkername and args.hordeworkername!="":
                workers_to_use = horde_worker_slots
                for w in range(0,workers_to_use):
                    wid = (w+1)
                    print(f"Launching horde worker {wid}...")
                    horde_thread = threading.Thread(target=run_horde_worker,args=(args,args.hordekey,args.hordeworkername,wid,workers_to_use))
                    horde_thread.daemon = True
                    horde_thread.start()
            else:
                print("Horde worker could not start. You need to specify a horde worker name with --hordeworkername")

        if args.beavernetkey:
            print("Launching BeaverNet worker...")
            beavernet_thread = threading.Thread(target=run_beavernet_worker, args=(args, args.beavernetkey, beavernet_worker_slots), daemon=True)
            beavernet_thread.start()

    #if post-ready script specified, execute it
    if args.onready:
        def onready_subprocess():
            print("Starting Post-Load subprocess...")
            subprocess.run(args.onready, shell=True)
        timer_thread = threading.Timer(1, onready_subprocess) #1 second delay
        timer_thread.start()

    if not start_server:
        if args.cli:
            print("\n===\nNow running KoboldCpp in Interactive Terminal Chat mode.\nType /quit or /exit to end session.\n")
            lastturns = []
            if args.prompt and args.prompt!="":
                lastturns.append({"role":"system","content":args.prompt})
                print(f"System Prompt:\n{args.prompt}\n")
            while True:
                try:
                    lastuserinput = input("> ")
                except EOFError:
                    print("\nTerminal input is unavailable or closed. Exiting CLI mode.", flush=True)
                    break
                if lastuserinput=="/quit" or lastuserinput=="/exit":
                    break
                if not lastuserinput:
                    continue
                lastturns.append({"role":"user","content":lastuserinput})
                payload = {"messages":lastturns}
                payload = transform_genparams(payload, 4, False) #to chat completions
                if args.debugmode < 1:
                    suppress_stdout()
                genout = generate(genparams=payload)
                if args.debugmode < 1:
                    restore_stdout()
                result = (genout["text"] if "text" in genout else "")
                if result:
                    lastturns.append({"role":"assistant","content":result})
                    if args.debugmode >= 1:
                        print() # native debug timing output does not end with a newline
                    print(result.strip() + "\n", flush=True)
                else:
                    print("(No Response Received)\n", flush=True)
        else:
            save_to_file = (args.benchmark and args.benchmark!="stdout" and args.benchmark!="")
            benchmaxctx = maxctx
            benchlen = args.genlimit if args.genlimit > 0 else 100
            benchtemp = 0.1
            benchtopk = 1
            benchreppen = 1
            benchbaneos = True
            benchmodel = sanitize_string(os.path.splitext(os.path.basename(modelname))[0])
            benchprompt = ""
            if args.prompt:
                benchprompt = args.prompt
                benchtopk = 100
                if not args.benchmark:
                    benchbaneos = False
            if args.benchmark:
                if os.path.exists(args.benchmark) and os.path.getsize(args.benchmark) > 1000000:
                    print("\nWarning: The benchmark CSV output file you selected exceeds 1MB. This is probably not what you want, did you select the wrong CSV file?\nFor safety, benchmark output will not be saved.")
                    save_to_file = False
                if save_to_file:
                    print(f"\nRunning benchmark (Save to File: {args.benchmark})...")
                else:
                    print("\nRunning benchmark (Not Saved)...")
                if benchprompt=="":
                    benchprompt = " 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1"
                    for i in range(0,14): #generate massive prompt
                        benchprompt += benchprompt
            genp = {
                "prompt":benchprompt,
                "max_length":benchlen,
                "max_context_length":benchmaxctx,
                "temperature":benchtemp,
                "top_k":benchtopk,
                "rep_pen":benchreppen,
                "ban_eos_token":benchbaneos
            }
            genout = generate(genparams=genp)
            result = genout['text']
            if args.prompt and not args.benchmark:
                restore_stdout()
                print(result)
            if args.benchmark:
                result = (result[:8] if len(result)>8 else "") if not args.prompt else result
                t_pp = float(handle.get_last_process_time())*float(benchmaxctx-benchlen)*0.001
                t_gen = float(handle.get_last_eval_time())*float(benchlen)*0.001
                s_pp = float(benchmaxctx-benchlen)/t_pp
                s_gen = float(benchlen)/t_gen
                datetimestamp = datetime.now(timezone.utc)
                benchflagstr = f"{str(vars(args))}"
                print(f"\nBenchmark Completed - v{KcppVersion} Results:\n======")
                print(f"Flags: {benchflagstr}")
                print(f"Timestamp: {datetimestamp}")
                print(f"Backend: {libname}")
                print(f"Layers: {args.gpulayers if not args.autofit else 'Autofit'}")
                print(f"Model: {benchmodel}")
                print(f"MaxCtx: {benchmaxctx}")
                print(f"GenAmount: {benchlen}\n-----")
                print(f"ProcessingTime: {t_pp:.3f}s")
                print(f"ProcessingSpeed: {s_pp:.2f}T/s")
                print(f"GenerationTime: {t_gen:.3f}s")
                print(f"GenerationSpeed: {s_gen:.2f}T/s")
                print(f"TotalTime: {(t_pp+t_gen):.3f}s")
                print(f"Output: {result}\n-----")
                if save_to_file:
                    try:
                        import csv
                        with open(args.benchmark, "a", newline="", encoding="utf-8") as file:
                            file.seek(0, 2)
                            writer = csv.writer(file)
                            if file.tell() == 0: #empty file
                                writer.writerow(["Timestamp","Backend","Layers","Model","MaxCtx","GenAmount","ProcessingTime","ProcessingSpeed","GenerationTime","GenerationSpeed","TotalTime","Output","Flags"])
                            writer.writerow([datetimestamp,libname,args.gpulayers,benchmodel,benchmaxctx,benchlen,f"{t_pp:.2f}",f"{s_pp:.2f}",f"{t_gen:.2f}",f"{s_gen:.2f}",f"{(t_pp+t_gen):.2f}",result,benchflagstr])
                    except Exception as e:
                        print(f"Error writing benchmark to file: {e}")
                if global_memory and using_gui_launcher and not save_to_file:
                    global_memory["input_to_exit"] = True
                    time.sleep(1)

    if start_server:
        if args.remotetunnel:
            if remote_url:
                print(f"======\nYour remote tunnel is ready, please connect to {remote_url}", flush=True)
        else:
            # Flush stdout for previous win32 issue so the client can see output.
            print(f"======\nPlease connect to custom endpoint at {endpoint_url}", flush=True)
        on_server_ready = None
        if agent_base_url:
            def on_server_ready():
                success = launch_kobold_agent_after_mcp_load(
                    mcp_load_thread,
                    agent_base_url,
                    args.password,
                    same_terminal=args.cli,
                    load_session=args.agentload,
                    request_timeout=args.reqtimeout,
                    no_certify=args.nocertify,
                )
                if args.cli:
                    raise SystemExit(0 if success else 1)
                return success
        asyncio.run(RunServerMultiThreaded(args.host, args.port, KcppServerRequestHandler, on_server_ready))
    else:
        # Flush stdout for previous win32 issue so the client can see output.
        if not args.prompt or args.benchmark or args.cli:
            print("Server was not started, main function complete. Idling.", flush=True)

if __name__ == '__main__':
    multiprocessing.freeze_support()

    def check_range(value_type, min_value, max_value):
        def range_checker(arg: str):
            try:
                f = value_type(arg)
            except ValueError:
                raise argparse.ArgumentTypeError(f'must be a valid {value_type}')
            if f < min_value or f > max_value:
                raise argparse.ArgumentTypeError(f'must be within [{min_value}, {max_value}]')
            return f
        return range_checker

    parser = argparse.ArgumentParser(description=f'KoboldCpp Server - Version {KcppVersion}')

    compatgroup = parser.add_mutually_exclusive_group()
    compatgroup.add_argument("--usecuda", "--usecublas", "--usehipblas", help="Use CUDA for GPU Acceleration. Requires CUDA. Enter a number afterwards to select and use 1 GPU. Leaving no number will use all GPUs.", nargs='*',metavar=('[main GPU ID]'), choices=['0','1','2','3','all',  'mmq','nommq','normal','lowvram','rowsplit'])
    compatgroup.add_argument("--usevulkan", help="Use Vulkan for GPU Acceleration. Can optionally specify one or more GPU Device ID (e.g. --usevulkan 0), leave blank to autodetect.", metavar=('[Device IDs]'), nargs='*', type=int, default=None)
    compatgroup.add_argument("--usecpu", help="Do not use any GPU acceleration (CPU Only)", action='store_true')
    modelgroup = parser.add_mutually_exclusive_group() #we want to be backwards compatible with the unnamed positional args
    modelgroup.add_argument("--model","-m", metavar=('[filenames]'), help="Model file to load. Accepts multiple values if they are URLs.", type=str, nargs='+', default=[])
    modelgroup.add_argument("model_param", help="Model file to load (positional)", nargs="?")
    parser.add_argument("--config", metavar=('[filename]'), help="Load settings from a .kcpps file. Explicit command-line arguments override the file", type=str, nargs=1)
    parser.add_argument("--contextsize","--ctx-size", "-c", help=f"Controls the memory allocated for maximum context size, only change if you need more RAM for big contexts. (default {default_maxctx}).",metavar=('[256 to 524288]'), type=check_range(int,256,524288), default=default_maxctx)
    parser.add_argument("--gpulayers","--gpu-layers","--n-gpu-layers","-ngl", help="Set number of layers to offload to GPU (when using GPU). Set to -1 to enable autofit (default), set to 0 to disable GPU offload.",metavar=('[GPU layers]'), nargs='?', const=1, type=int, default=-1)
    parser.add_argument("--host", metavar=('[ipaddr]'), help="Host IP to listen on. If this flag is not set, all routable interfaces are accepted.", default="")
    parser.add_argument("--launch", help="Launches a web browser when load is completed.", action='store_true')
    parser.add_argument("--tensor_split","--tensorsplit","--tensor-split","-ts", help="For CUDA and Vulkan only, ratio to split tensors across multiple GPUs, space-separated list of proportions, e.g. 7 3", metavar=('[Ratios]'), type=float, nargs='+')
    parser.add_argument("--threads","-t", metavar=('[threads]'), help="Use a custom number of threads if specified. Otherwise, uses an amount based on CPU cores", type=int, default=get_default_threads())
    portgroup = parser.add_mutually_exclusive_group() #we want to be backwards compatible with the unnamed positional args
    portgroup.add_argument("--port", metavar=('[portnumber]'), help=f"Port to listen on. (Defaults to {defaultport})", default=defaultport, type=int, action='store')
    portgroup.add_argument("port_param", help="Port to listen on (positional)", default=defaultport, nargs="?", type=int, action='store')
    parser.add_argument("--version", help="Prints version and exits.", action='store_true')

    #more advanced params
    advparser = parser.add_argument_group('Advanced Commands')
    advparser.add_argument("--agent", help="Launches the simple KoboldCpp Agent in a new terminal window, or the current terminal with --cli.", action='store_true')
    advparser.add_argument("--agentload", metavar=('[filename]'), help="Load a KoboldCpp Agent JSON save file when launching the agent.", default="")
    advparser.add_argument("--analyze", metavar=('[filename]'), help="Reads the metadata, weight types and tensor names in any GGUF or safetensors file.", default="")
    advparser.add_argument("--autofit","--fit","-fit", help="Forces autofit, which attempts to fit the model in the best possible way. Overrides everything else.", action='store_true')
    advparser.add_argument("--autofitpadding", metavar=('[padding in MB]'), help="How much spare allowance in MB should autofit reserve? If it's too little, the load might fail.", type=int, default=default_autofit_padding)
    advparser.add_argument("--batchsize","--blasbatchsize","--batch-size","-b", help="Sets the logical batch size used in batched processing (default 512). Setting it to -1 disables batched mode, but keeps other benefits like GPU offload.", type=int,choices=[-1,16,32,64,128,256,512,1024,2048,4096], default=512)
    advparser.add_argument("--vk-fa-max-kv-per-split", "--vulkan-fa-max-kv-per-split", dest="vkfamaxkvpersplit", help="Vulkan Flash Attention: maximum KV positions assigned to one split. Set 0 to disable the additional split cap (default 4096).", type=check_range(int, 0, 4294967295), default=4096)
    advparser.add_argument("--vk-fa-min-query-rows", "--vulkan-fa-min-query-rows", dest="vkfaminqueryrows", help="Vulkan Flash Attention: minimum query rows required to use separate per-split submissions; keeps token-by-token decode on the combined dispatch (default 64).", type=check_range(int, 1, 4294967295), default=64)
    vk_fa_submit_group = advparser.add_mutually_exclusive_group()
    vk_fa_submit_group.add_argument("--vk-fa-submit-each-split", "--vulkan-fa-submit-each-split", dest="vkfasubmiteachsplit", help="Enable separate Vulkan submission/wait for each Flash Attention KV split (default).", action="store_true")
    vk_fa_submit_group.add_argument("--no-vk-fa-submit-each-split", "--no-vulkan-fa-submit-each-split", dest="vkfasubmiteachsplit", help="Disable separate Vulkan submission/wait for each Flash Attention KV split.", action="store_false")
    parser.set_defaults(vkfasubmiteachsplit=True)
    vk_fa_diagnostics_group = advparser.add_mutually_exclusive_group()
    vk_fa_diagnostics_group.add_argument("--vk-fa-diagnostics", "--vulkan-fa-diagnostics", dest="vkfadiagnostics", help="Enable verbose Vulkan Flash Attention planning, dispatch, and per-partition submit/wait logs.", action="store_true")
    vk_fa_diagnostics_group.add_argument("--no-vk-fa-diagnostics", "--no-vulkan-fa-diagnostics", dest="vkfadiagnostics", help="Disable verbose Vulkan Flash Attention diagnostics.", action="store_false")
    parser.set_defaults(vkfadiagnostics=False)
    advparser.add_argument("--ubatchsize","--ubatch-size","-ub", help="Sets the physical batch size used in batched processing. Setting it to -1 uses the same value as batchsize (default).", type=int,choices=[-1,16,32,64,128,256,512,1024,2048,4096], default=-1)
    advparser.add_argument("--benchmark", help="Do not start server, instead run benchmarks. If filename is provided, appends results to provided file.", metavar=('[filename]'), nargs='?', const="stdout", type=str, default=None)
    advparser.add_argument("--blasthreads","--batchthreads","--threadsbatch","--threads-batch", help="Use a different number of threads during batching if specified. Otherwise, has the same value as --threads",metavar=('[threads]'), type=int, default=0)
    advparser.add_argument("--chatcompletionsadapter", metavar=('[filename]'), help="Select an optional ChatCompletions Adapter JSON file to force custom instruct tags.", default="AutoGuess")
    advparser.add_argument("--cli", help="Runs interactive terminal chat without an HTTP server. With --agent, runs the agent in this terminal using a loopback HTTP server.", action='store_true')
    advparser.add_argument("--debugmode", help="Shows additional debug info in the terminal. Levels: -1 (Horde-quiet, suppresses non-essential prints; auto-applied when Horde args are set), 0 (default, normal output), 1 (verbose: extra slot/cache info, larger print buffers, retains horde-debug prefix). Passing the flag without a value implies 1.", nargs='?', const=1, type=int, default=0)
    advparser.add_argument("--defaultgenamt", help="How many tokens to generate by default, if not specified. Must be smaller than context size. Usually, your frontend GUI will override this.", type=check_range(int,64,32768), default=default_genlen)
    advparser.add_argument("--device", "-dev", metavar=('<dev1,dev2,..>'), help="Set llama.cpp compatible device selection override. Comma separated. Overrides normal device choices.", default="")
    advparser.add_argument("--downloaddir", metavar=('[directory]'), help="Specify a directory that models will be downloaded to or searched from, if unset uses the working directory.", default="")
    advparser.add_argument("--draftamount","--draft-max","--draft-n","--spec-draft-n-max", metavar=('[tokens]'), help="How many tokens to draft per chunk before verifying results", type=int, default=default_draft_amount)
    advparser.add_argument("--draftgpulayers","--gpu-layers-draft","--n-gpu-layers-draft","-ngld", metavar=('[layers]'), help="How many layers to offload to GPU for the draft model (default=full offload)", type=int, default=999)
    advparser.add_argument("--draftgpusplit", help="GPU layer distribution ratio for draft model (default=same as main). Only works if multi-GPUs selected for MAIN model and tensor_split is set!", metavar=('[Ratios]'), type=float, nargs='+')
    advparser.add_argument("--draftmodel","--model-draft","-md", metavar=('[filename]'), help="Load a small draft model for speculative decoding. It will be fully offloaded. Vocab must match the main model.", default="")
    advparser.add_argument("--enableguidance", help="Enables the use of Classifier-Free-Guidance, which allows the use of negative prompts. Has performance and memory impact.", action='store_true')
    advparser.add_argument("--exportconfig", help="Exports the current selected arguments as a .kcpps settings file", metavar=('[filename]'), type=str, default="")
    advparser.add_argument("--exporttemplate", help="Exports the current selected arguments as a .kcppt template file", metavar=('[filename]'), type=str, default="")
    advparser.add_argument("--failsafe", help="Use failsafe mode, extremely old CPU compatibility mode that should work on all devices.", action='store_true')
    advparser.add_argument("--foreground", help="Windows only. Sends the terminal to the foreground every time a new prompt is generated. This helps avoid some idle slowdown issues.", action='store_true')
    advparser.add_argument("--gendefaults", metavar=('{"parameter":"value",...}'), help="Sets extra default parameters for some fields in API requests, as a JSON string.", default="")
    advparser.add_argument("--gendefaultsoverwrite", help="Allow the gendefaults parameters to overwrite the original value in API payloads.", action='store_true')
    advparser.add_argument("--genlimit","--promptlimit", help="Sets the maximum number of generated tokens, it will restrict all generations to this or lower. Also usable with --prompt or --benchmark. If you're looking to increase the default token limit, use --defaultgenamt instead.",metavar=('[token limit]'), type=int, default=0)
    advparser.add_argument("--highpriority", help="Experimental flag. If set, increases the process CPU priority, potentially speeding up generation. Use caution.", action='store_true')
    advparser.add_argument("--ignoremissing", help="Ignores all missing non-essential files, just skipping them instead.", action='store_true')
    advparser.add_argument("--jinja", "--jinja_tools", "--jinja-tools", "--jinjatools", dest="jinja", help="Enables Jinja chat template formatting, including tool calls. Falls back to universal formatting if Jinja fails.", action='store_true')
    advparser.add_argument("--jinja_kwargs","--jinja-kwargs","--jinjakwargs","--chat-template-kwargs", metavar=('{"parameter":"value",...}'), help="Set additional fields for Jinja JSON template parser, must be a valid JSON object.", default="")
    advparser.add_argument("--jinjatemplate","--chat-template-file", metavar=('[filename]'), help="Select a custom Jinja chat template, will overwrite model jinja chat template", default="")
    advparser.add_argument("--jinjathink", help="A quick way to enable or disable thinking in the jinja template.", type=str, choices=['default','true','false'], default="default")
    advparser.add_argument("--lora", help="GGUF models only, applies a lora file on top of model.", metavar=('[lora_filename]'), nargs='+')
    advparser.add_argument("--loramult", metavar=('[amount]'), help="Multiplier for the Text LORA model to be applied.", type=float, default=1.0)
    advparser.add_argument("--lowvram","-nkvo","--no-kv-offload", help="If supported by the backend, do not offload KV to GPU (lowvram mode). Not recommended, will be slow.", action='store_true')
    advparser.add_argument("--noopoffload", "--no-op-offload", "-noo", dest="no_op_offload", help="GGUF models only. Disable offloading host tensor operations to the GPU. Model layer and KV cache offloading are controlled separately.", action='store_true')
    advparser.add_argument("--maingpu","--main-gpu","-mg", help="Only used in a multi-gpu setup. Sets the index of the main GPU that will be used.",metavar=('[Device ID]'), type=int, default=-1)
    advparser.add_argument("--maxrequestsize", metavar=('[size in MB]'), help="Specify a max request payload size. Any requests to the server larger than this size will be dropped. Do not change if unsure.", type=int, default=32)
    advparser.add_argument("--mcpfile", metavar=('[mcp json file]'), help="Specify path to mcp.json which contains the Cladue Desktop compatible MCP server config.", default="")
    advparser.add_argument("--mmproj", metavar=('[filename]'), help="Select a multimodal projector file for vision models.", default="")
    advparser.add_argument("--mmprojcpu","--no-mmproj-offload", help="Force CLIP for Vision mmproj always on CPU.", action='store_true')
    advparser.add_argument("--lazy-mode", "--lazymode", dest="lazy_mode", choices=["auto", "on", "off"], default="auto", help="On-demand reading of architecture-marked tensors such as Qwen PLE embeddings: auto for tensors larger than 4 GiB, on to force lazy reading, off to keep them resident (default=auto).")
    advparser.add_argument("--moe-cache-mib", "--moecache", dest="moe_cache_mib", type=check_range(int, 0, 2147483647), default=0, metavar="MiB", help="Experimental GPU cache size in MiB for CPU-resident MoE experts. Split among GPUs like layers. Uses additional VRAM; combine with --moecpu or --autofit (default=0, disabled).")
    advparser.add_argument("--moecpu","--n-cpu-moe", "-ncmoe", metavar=('[layers affected]'), help="Keep the Mixture of Experts (MoE) weights of the first N layers in the CPU. If no value is provided, applies to all layers.", nargs='?', const=999, type=int, default=0)
    advparser.add_argument("--ffncpu","--n-cpu-ffn", "-ncffn", metavar=('[layers affected]'), help="Keep the dense FFN weights of the first N layers in the CPU. If no value is provided, applies to all layers.", nargs='?', const=999, type=int, default=0)
    advparser.add_argument("--moeexperts", metavar=('[num of experts]'), help="How many experts to use for MoE models (default=follow gguf)", type=int, default=-1)
    advparser.add_argument("--multiplayer", help="Hosts a shared multiplayer session that others can join.", action='store_true')
    advparser.add_argument("--nocertify", help="Allows insecure SSL connections. Use this if you have cert errors and need to bypass certificate restrictions.", action='store_true')
    advparser.add_argument("--nofastforward", help="If set, do not attempt to fast forward GGUF context (always reprocess). Will also enable noshift", action='store_true')
    advparser.add_argument("--noflashattention","--no-flash-attn","-nofa", help="Disables flash attention.", action='store_true')
    advparser.add_argument("--noavx2", help="Do not use AVX2 instructions, a slower compatibility mode for older devices.", action='store_true')
    advparser.add_argument("--nobostoken", help="Prevents BOS token from being added at the start of any prompt. Usually NOT recommended for most models.", action='store_true')
    advparser.add_argument("--nommq", help="Disables MMQ, only used for cuda backend. This flag may be removed in future.", action='store_true')
    advparser.add_argument("--nomodel", help="Allows you to launch the GUI alone, without selecting any model.", action='store_true')
    advparser.add_argument("--noshift","--no-context-shift", help="If set, do not attempt to Trim and Shift the GGUF context.", action='store_true')
    advparser.add_argument("--noswa","--swa-full", help="If set, uses full-size SWA KV Cache. Otherwise, SWA will be enabled automatically on models that support it. SWA saves memory but cannot be used with context shifting.", action='store_true')
    advparser.add_argument("--onready", help="An optional shell command to execute after the model has been loaded.", metavar=('[shell command]'), type=str, default="")
    advparser.add_argument("--allow-config-onready", help="Allow .kcpps config files loaded after launch to set --onready commands. Only use with trusted configs.", action='store_true')
    advparser.add_argument("--overridekv","--override-kv", metavar=('[name=type:value]'), help="Override metadata value by key. Separate multiple values with commas. Format is name=type:value. Types: int, float, bool, str", default="")
    advparser.add_argument("--overridenativecontext", help="Overrides the native trained context of the loaded model with a custom value to be used for Rope scaling.",metavar=('[trained context]'), type=int, default=0)
    advparser.add_argument("--overridetensors","--override-tensor","-ot", metavar=('[tensor name pattern=buffer type]'), help="Override selected backend for specific tensors matching tensor_name_regex_pattern=buffer_type, same as in llama.cpp.", default="")
    advparser.add_argument("--parallelrequests","--continuous-batching","--contbatch", help="Allows multiple text and multimodal generation requests to be processed in parallel (Experimental).", metavar=('[slots]'), type=check_range(int,0,32), default=1)
    advparser.add_argument("--paralleltotalcontext","--parallel-total-context", help="Sets the total shared KV cache size in tokens for parallel requests. Defaults to --contextsize when unset; lower values are raised to --contextsize.", metavar=('[tokens]'), type=check_range(int,0,2147483647), default=0)
    advparser.add_argument("--password", metavar=('[API key]'), help="Require a Bearer API key for generation endpoints and disable NoScript mode. Can also be set with env var KCPP_PASSWORD", default=os.getenv('KCPP_PASSWORD',None))
    advparser.add_argument("--preloadstory", metavar=('[savefile]'), help="Configures a prepared story json save file to be hosted on the server, which frontends (such as KoboldAI Lite) can access over the API.", default="")
    advparser.add_argument("--prompt","-p", metavar=('[prompt]'), help="Passing a prompt string triggers a direct inference, loading the model, outputs the response to stdout and exits. Can be used alone or with benchmark.", type=str, default="")
    advparser.add_argument("--quantkv", help="Sets the KV cache data type quantization, options are f16/bf16/q8_0/q5_1/q4_0. Requires Flash Attention for full effect, otherwise only K cache is quantized.",metavar=('[quantization level f16/bf16/q8_0/q5_1/q4_0]'), type=str, choices=["f16","bf16","q8_0","q5_1","q4_0","0","1","2","3"], default="f16")
    advparser.add_argument("--queuelimit", help="Set maximum number of queued incoming requests allowed.", metavar=('limit'), type=int, default=queue_concurrent_limit)
    advparser.add_argument("--quiet", help="Enable quiet mode, which hides generation inputs and outputs in the terminal. Quiet mode is automatically enabled when running a horde worker.", action='store_true')
    advparser.add_argument("--ratelimit", metavar=('[seconds]'), help="If enabled, rate limit generative request by IP address. Each IP can only send a new request once per X seconds.", type=int, default=0)
    advparser.add_argument("--reasoningeffort", help="A quick way to set the default reasoning effort. API values override this.", type=str, choices=['default','none','low','medium','high','xhigh'], default="default")
    advparser.add_argument("--remotetunnel", help="Uses Cloudflare to create a remote tunnel, allowing you to access koboldcpp remotely over the internet even behind a firewall.", action='store_true')
    advparser.add_argument("--ropeconfig", help="If set, uses customized RoPE scaling from configured frequency scale and frequency base (e.g. --ropeconfig 0.25 10000). Otherwise, uses NTK-Aware scaling set automatically based on context size. For linear rope, simply set the freq-scale and ignore the freq-base",metavar=('[rope-freq-scale]', '[rope-freq-base]'), default=[0.0, 10000.0], type=float, nargs='+')
    advparser.add_argument("--savedatafile", metavar=('[savefile]'), help="If enabled, creates or opens a persistent database file on the server, that allows users to save and load their data remotely. A new file is created if it does not exist.", default="")
    advparser.add_argument("--singleinstance", help="Allows this KoboldCpp instance to be shut down by any new instance requesting the same port, preventing duplicate servers from clashing on a port.", action='store_true')
    advparser.add_argument("--smartcache", help="Enables intelligent context switching by saving KV cache snapshots to RAM. Requires fast forwarding.", metavar=('limit'), nargs='?', const=1, type=int, default=0)
    advparser.add_argument("--smartcontext", help="Reserving a portion of context to try processing less frequently. Outdated. Not recommended.", action='store_true')
    advparser.add_argument("--splitmode","-sm","--split-mode", help="How to split the model across multiple GPUs", metavar=('[split mode]'), type=str, choices=splitmode_choices, default=splitmode_choices[0])
    advparser.add_argument("--ssl", help="Allows all content to be served over SSL instead. A valid UNENCRYPTED SSL cert and key .pem files must be provided", metavar=('[cert_pem]', '[key_pem]'), nargs='+')
    advparser.add_argument("--swapadding", help="How much extra to pad the SWA KV cache, this affects the rewind limit before reprocessing is forced.", type=int, default=swa_padding_default)
    advparser.add_argument("--unpack", help="Extracts the file contents of the KoboldCpp binary into a target directory.", metavar=('destination'), type=str, default="")
    advparser.add_argument("--usemtp", help="Enables MTP layers to be used for drafting (speculative decoding) if present", action='store_true')
    advparser.add_argument("--usemlock","--mlock", help="Enables mlock, preventing the RAM used to load the model from being paged out. Not usually recommended.", action='store_true')
    compatgroup3 = advparser.add_mutually_exclusive_group()
    compatgroup3.add_argument("--usemmap", help="If set, uses mmap to load model.", action='store_true')
    compatgroup3.add_argument("--usedirectio","--directio","--direct-io","-dio", help="Use direct I/O to load GGUF models if available. May improve cold-load times on some storage.", action='store_true')
    advparser.add_argument("--visionmaxres", metavar=('[max px]'), help="Clamp MMProj vision maximum allowed resolution. Allowed values are between 512 to 2048 px (default 1024).", type=int, default=default_visionmaxres)
    advparser.add_argument("--visionmaxtokens","--image-max-tokens", metavar=('[tokens]'), help="Override the maximum tokens for the MMProj embedding (default -1).", type=int, default=-1)
    advparser.add_argument("--visionmintokens","--image-min-tokens", metavar=('[tokens]'), help="Override the minimum tokens for the MMProj embedding (default -1).", type=int, default=-1)
    advparser.add_argument("--websearch", help="Enable the local search engine proxy so Web Searches can be done.", action='store_true')
    compatgroup2 = advparser.add_mutually_exclusive_group()
    compatgroup2.add_argument("--showgui", help="Always show the GUI instead of launching the model right away when loading settings from a .kcpps file.", action='store_true')
    compatgroup2.add_argument("--skiplauncher", help="Doesn't display or use the GUI launcher. Overrides showgui.", action='store_true')

    hordeparsergroup = parser.add_argument_group('Horde Worker Commands')
    hordeparsergroup.add_argument("--hordemodelname", metavar=('[name]'), help="Sets your AI Horde display model name.", default="")
    hordeparsergroup.add_argument("--hordeworkername", metavar=('[name]'), help="Sets your AI Horde worker name.", default="")
    hordeparsergroup.add_argument("--hordekey", metavar=('[apikey]'), help="Sets your AI Horde API key.", default="")
    hordeparsergroup.add_argument("--hordemaxctx", metavar=('[amount]'), help="Sets the maximum context length your worker will accept from an AI Horde job. If 0, matches main context limit.", type=int, default=0)
    hordeparsergroup.add_argument("--hordegenlen", metavar=('[amount]'), help="Sets the maximum number of tokens your worker will generate from an AI horde job.", type=int, default=0)

    beavernetparsergroup = parser.add_argument_group('BeaverNet Worker Commands')
    beavernetparsergroup.add_argument("--beavernetkey", metavar=('[apikey]'), help="Sets your BeaverNet provider API key and enables the embedded BeaverNet worker.", default="")

    sdparsergroup = parser.add_argument_group('Image Generation Commands')
    sdparsergroup.add_argument("--sdaudiovae", metavar=('[filename]'), help="Specify an image generation audio VAE for LTX2.3 video generation.", default="")
    sdparsergroup.add_argument("--sdclamped", metavar=('[maxres]'), help="If specified, limit generation steps and image size for shared use. Accepts an extra optional parameter that indicates maximum resolution (eg. 768 clamps to 768x768, min 512px, disabled if 0).", nargs='?', const=512, type=int, default=0)
    sdparsergroup.add_argument("--sdclampedsoft", metavar=('[maxres]'), help="If specified, limit max image size to curb memory usage. Similar to --sdclamped, but less strict, allows trade-offs between width and height (e.g. 640 would allow 640x640, 512x768 and 768x512 images).", type=int, default=0)
    sdparsergroup.add_argument("--sdclip1", "--sdclipl", metavar=('[filename]'), help="Specify first safetensors Clip model. Leave blank if prebaked or unused.", default="")
    sdparsergroup.add_argument("--sdclip2", "--sdclipg", metavar=('[filename]'), help="Specify second safetensors Clip model. Leave blank if prebaked or unused. Put tokenizer here if required.", default="")
    sdparsergroup.add_argument("--sdclipdevice", metavar=('[Device ID]'), help=f"CLIP / T5 / LLM device for image generation. GPU index, -1 or 'main' for the main GPU, or 'CPU' (default: {default_sdclipdevice}).", type=sd_get_device_number, default=None)
    sdparsergroup.add_argument("--sdconvdirect", help="Enables Conv2D Direct. May improve performance or reduce memory usage. Might crash if not supported by the backend. Can be 'off' (default) to disable, 'full' to turn it on for all operations, or 'vaeonly' to enable only for the VAE.", type=sd_convdirect_option, choices=sd_convdirect_choices, default=sd_convdirect_choices[0])
    sdparsergroup.add_argument("--sdflashattention", help="Enables Flash Attention for image generation.", action='store_true')
    sdparsergrouplora = sdparsergroup.add_mutually_exclusive_group()
    sdparsergrouplora.add_argument("--sdlora", metavar=('[filename]'), help="Specify image generation LoRAs safetensors models to be applied. Multiple LoRAs are accepted.", nargs='+')
    sdparsergroup.add_argument("--sdloramult", metavar=('[amounts]'), help="Multipliers for the image LoRA model to be applied.", type=float, nargs='+', default=[1.0])
    sdparsergroup.add_argument("--sdmaingpu", metavar=('[Device ID]'), help="If specified, Image Generation weights will be placed on the selected GPU index. GPU index, -1 or 'main' for the main GPU, or 'CPU' (default: 'main')", type=sd_get_device_number, default=None)
    sdparsergroup.add_argument("--sdmodel", metavar=('[filename]'), help="Specify an image generation safetensors or gguf model to enable image generation.", default="")
    sdparsergroup.add_argument("--sdoffloadcpu", help="Offload image weights in RAM to save VRAM, swap into VRAM when needed.", action='store_true')
    sdparsergroup.add_argument("--sdphotomaker", metavar=('[filename]'), help="PhotoMaker is a model that allows face cloning. Specify a PhotoMaker safetensors model which will be applied replacing img2img. SDXL models only. Leave blank if unused.", default="")
    sdparsergrouplora.add_argument("--sdquant",  metavar=('[quantization level 0/1/2]'), help="If specified, loads the model quantized to save memory. 0=off, 1=q8, 2=q4", type=int, choices=[0,1,2], nargs="?", const=2, default=0)
    sdparsergroup.add_argument("--sdllm", metavar=('[filename]'), help="Specify an image generation text encoder or LLM (.safetensors or .gguf). Leave blank if prebaked or unused.", default="")
    sdparsergroup.add_argument("--sdthreads", metavar=('[threads]'), help="Use a different number of threads for image generation if specified. Otherwise, has the same value as --threads.", type=int, default=0)
    sdparsergroup.add_argument("--sdtiledvae", metavar=('[maxres]'), help="Adjust the automatic VAE tiling trigger for images above this size. 0 disables vae tiling.", type=int, default=default_vae_tile_threshold)
    sdparsergroup.add_argument("--sdupscaler", metavar=('[filename]'), help="You can use ESRGAN as an upscaling model to resize images. Leave blank if unused.", default="")
    sdparsergroupvae = sdparsergroup.add_mutually_exclusive_group()
    sdparsergroupvae.add_argument("--sdvae", metavar=('[filename]'), help="Specify an image generation safetensors VAE which replaces the one in the model.", default="")
    sdparsergroupvae.add_argument("--sdvaeauto", help="Uses a built-in tiny VAE via TAE SD, which is very fast, and fixed bad VAEs.", action='store_true')
    sdparsergroup.add_argument("--sdvaedevice", metavar=('[Device ID]'), help=f"VAE device for image generation. GPU index, -1 or 'main' for the main GPU, or 'CPU' (default: {default_sdvaedevice}).", type=sd_get_device_number, default=None)
    sdparsergroup.add_argument("--sdvramlimit", metavar=('[limit MB]'), help="If set, prevent VRAM usage from image gen from using more than this many MB.", type=int, default=0)

    whisperparsergroup = parser.add_argument_group('Audio Transcription Commands')
    whisperparsergroup.add_argument("--transcribemodel", metavar=('[filename]'), help="Specify a Whisper .bin or Audio.cpp ASR .gguf for speech-to-text, or SheetSage2 .gguf for music-to-ABC transcription.", default="")
    whisperparsergroup.add_argument("--transcribealigner", metavar=('[filename]'), help="Optional Qwen3 or MMS Forced Aligner GGUF used for word timestamps.", default="")

    ttsparsergroup = parser.add_argument_group('TTS Narration Commands')
    ttsparsergroup.add_argument("--ttsmodel", metavar=('[filename]'), help="Specify the TTS Text-To-Speech GGUF model.", default="")
    ttsparsergroup.add_argument("--ttswavtokenizer", "--ttsmmproj", dest="ttswavtokenizer", metavar=('[filename]'), help="Specify the extra TTS GGUF (WavTokenizer or audio projector).", default="")
    ttsparsergroup.add_argument("--ttsgpu", help="Use the GPU for TTS.", action='store_true')
    ttsparsergroup.add_argument("--ttsmaxlen", help="Limit number of words generated with TTS.",  type=int, default=default_ttsmaxlen)
    ttsparsergroup.add_argument("--ttsthreads", metavar=('[threads]'), help="Use a different number of threads for TTS if specified. Otherwise, has the same value as --threads.", type=int, default=0)
    ttsparsergroup.add_argument("--ttsdir", metavar=('[directory]'), help="Select directory containing voices for voice cloning.", default="")

    musicparsergroup = parser.add_argument_group('Music Gen Commands')
    musicparsergroup.add_argument("--musicllm", metavar=('[filename]'), help="Select music LLM model (e.g. ACE-Step LM or yue2-3b-q8_0.gguf)", default="")
    musicparsergroup.add_argument("--musicembeddings", metavar=('[filename]'), help="Select music embedding model (e.g Qwen3-Embedding-0.6B)", default="")
    musicparsergroup.add_argument("--musicdiffusion", metavar=('[filename]'), help="Select music diffusion (DiT) model (e.g acestep-v15-turbo)", default="")
    musicparsergroup.add_argument("--musicvae", metavar=('[filename]'), help="Select music VAE model (e.g. yue2-vae-f16.gguf)", default="")
    musicparsergroup.add_argument("--musiclowvram", help="Unload music models when not in use", action='store_true')

    embeddingsparsergroup = parser.add_argument_group('Embeddings Model Commands')
    embeddingsparsergroup.add_argument("--embeddingsmodel", metavar=('[filename]'), help="Specify an embeddings model to be loaded for generating embedding vectors.", default="")
    embeddingsparsergroup.add_argument("--embeddingsmaxctx", metavar=('[amount]'), help="Overrides the default maximum supported context of an embeddings model (defaults to trained context).", type=int, default=default_embeddingsmaxctx)
    embeddingsparsergroup.add_argument("--embeddingsgpu", help="Attempts to offload layers of the embeddings model to GPU. Usually not needed.", action='store_true')

    rpcgroup = parser.add_argument_group('RPC Commands')
    rpcgroup.add_argument("--rpcmode", help="RPC allows GPUs to be shared over the network. connect=access a remote GPU, host=share your GPU",metavar=('[disabled/connect/host]'), type=str, choices=["disabled","connect","host"], default="disabled")
    rpcgroupA = rpcgroup.add_mutually_exclusive_group()
    rpcgroupA.add_argument("--rpcport", metavar=('[portnumber]'), help=f"RPC host mode only. Port for RPC server to listen on (default: {default_rpc_port}).", default=default_rpc_port, type=int)
    rpcgroup.add_argument("--rpchost", metavar=('[IP address]'), help="RPC host mode only. IP address for RPC server to listen on. Use 0.0.0.0 for all interfaces, 127.0.0.1 for localhost only.", default="0.0.0.0", type=str)
    rpcgroup.add_argument("--rpcdevice", metavar=('<dev1,dev2,..>'), help="RPC host mode only. Set specific devices to use for RPC server. Comma separated. Overrides normal RPC device choices.", default="")
    rpcgroup.add_argument("--rpccache", metavar="<directory>", help="RPC host mode only. Cache large weight tensors received from clients in the explicitly provided directory, so reloading the same model skips sending them over the network. Cache files are never deleted, and any connected client can write to the cache, so only use with trusted clients.", default="")
    rpcgroupA.add_argument("--rpctargets", metavar=('[remotehost1:port1,remotehost2:port2]'), help="RPC connect mode only. Specify a comma separated list of remote RPC endpoints to connect to e.g. 127.0.0.1:5551,127.0.0.1:5552", default="", type=str)

    admingroup = parser.add_argument_group('Administration Commands')
    admingroup.add_argument("--admin", help="Enables admin mode, allowing you to unload and reload different configurations or models.", action='store_true')
    admingroup.add_argument("--adminpassword", metavar=('[password]'), help="Require a password to access admin functions. You are strongly advised to use one for publically accessible instances! Can also be set with env var KCPP_ADMINPASSWORD", default=os.getenv('KCPP_ADMINPASSWORD',None))
    admingroup.add_argument("--admindir", metavar=('[directory]'), help="Specify a directory to look for .kcpps configs in, which can be used to swap models.", default="")
    admingroup.add_argument("--adminunloadtimeout", help="Set an idle timeout in seconds after which KoboldCpp will automatically unload the current model.", type=int, default=0)
    admingroup.add_argument("--routermode", help="Router mode uses a reverse proxy router, allowing you to easily hotswap models and configs within a single request. Requires admin mode.", action='store_true')
    admingroup.add_argument("--reqtimeout", metavar=('[seconds]'), help="Timeout in seconds for HTTP requests. Use 0 for the default timeout.", type=parse_reqtimeout, default=default_reqtimeout)
    admingroup.add_argument("--autoswapmode", help="Autoswap mode builds on router mode to allow switching of model types within the same config automatically. Requires admin mode and router mode. All models desired must be defined within the same config.", action='store_true')
    admingroup.add_argument("--autoswapthreshold", help=f"Keep model families at or below this combined file size resident in autoswap mode, in MB (default {default_autoswap_threshold}). Only one model family above the threshold is loaded at a time.", type=check_range(int,0,1048576), default=default_autoswap_threshold)
    admingroup.add_argument("--baseconfig", help="Specify a base .kcpps config to apply, if no custom base config is selected during a model swap", default="")

    deprecatedgroup = parser.add_argument_group('Deprecated Commands, DO NOT USE!')
    deprecatedgroup.add_argument("--hordeconfig", help=argparse.SUPPRESS, nargs='+')
    deprecatedgroup.add_argument("--sdconfig", help=argparse.SUPPRESS, nargs='+')
    deprecatedgroup.add_argument("--whispermodel", help=argparse.SUPPRESS, metavar=('[filename]'))
    compatgroup.add_argument("--noblas", help=argparse.SUPPRESS, action='store_true')
    compatgroup3.add_argument("--nommap","--no-mmap", help=argparse.SUPPRESS, action='store_true')
    deprecatedgroup.add_argument("--nopipelineparallel", help=argparse.SUPPRESS, action='store_true') #now to automatically enable when ubatch < batchsize and multigpu
    deprecatedgroup.add_argument("--pipelineparallel", help=argparse.SUPPRESS, action='store_true') #changed to nopipelineparallel
    deprecatedgroup.add_argument("--sdnotile", help=argparse.SUPPRESS, action='store_true') # legacy option, see sdtiledvae
    deprecatedgroup.add_argument("--sdt5xxl", help=argparse.SUPPRESS, metavar=('[filename]')) # legacy option, see sdllm
    deprecatedgroup.add_argument("--sdvaecpu", help=argparse.SUPPRESS, action='store_true') # legacy option, see sdvaedevice
    deprecatedgroup.add_argument("--sdclipgpu", help=argparse.SUPPRESS, action='store_true') # legacy option, see sdclipdevice
    deprecatedgroup.add_argument("--forceversion", help=argparse.SUPPRESS, action='store_true') #no longer used
    deprecatedgroup.add_argument("--sdgendefaults", help=argparse.SUPPRESS, action='store_true') # legacy option, see gendefaults
    deprecatedgroup.add_argument("--flashattention","--flash-attn","-fa", help=argparse.SUPPRESS, action='store_true') #flash attention now default on
    deprecatedgroup.add_argument("--useswa", help=argparse.SUPPRESS, action='store_true')
    deprecatedgroup.add_argument("--multiuser", help=argparse.SUPPRESS, metavar=('limit'), type=int, nargs='?', const=queue_concurrent_limit, default=None)

    internalgroup = parser.add_argument_group('Internal Commands')
    internalgroup.add_argument("--testmemory", help=argparse.SUPPRESS, action='store_true')
    internalgroup.add_argument("--run-bundled-agent", "--run-agent", dest="run_bundled_agent", help=argparse.SUPPRESS, action='store_true')
    internalgroup.add_argument("--agent-base-url", help=argparse.SUPPRESS, default=None)
    internalgroup.add_argument("--agent-api-key", help=argparse.SUPPRESS, default=None)

    launch_args = parser.parse_args()
    cli_arg_overrides = get_cli_arg_overrides(parser)
    recovery_state_path = os.environ.get(DEVICE_RECOVERY_LAUNCH_STATE_ENV)
    if recovery_state_path:
        try:
            launch_args = _device_loss_recovery_restore_launch_state(launch_args, recovery_state_path)
        except Exception as recovery_state_error:
            # Do not silently fall back to the GUI/model picker after a recovery
            # handoff failure: that can leave the API offline or load another model.
            print(
                "[Device Recovery] FATAL: could not restore the saved launch configuration: "
                f"{type(recovery_state_error).__name__}: {recovery_state_error}",
                flush=True,
            )
            raise SystemExit(2)
    main(launch_args=launch_args,default_args=parser.parse_args([]))
