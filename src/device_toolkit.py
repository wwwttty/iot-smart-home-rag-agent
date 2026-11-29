# SPDX-License-Identifier: MIT
"""Validated single-process JSON simulator; never claims to command real hardware."""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from agno.tools import Toolkit
from pydantic import BaseModel, ConfigDict, ValidationError, ValidationInfo, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[1]
STATE_LOCK = threading.RLock()
DeviceId = Literal['living_room_ac', 'bedroom_ac', 'fresh_air_system', 'living_room_light']
Action = Literal['turn_on', 'turn_off', 'set_temperature', 'set_mode']
ROOMS = {'living_room': 'living_room_ac', 'bedroom': 'bedroom_ac'}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class DeviceControlParams(BaseModel):
    """The value validator is also invoked for omitted/default values."""
    model_config = ConfigDict(extra='forbid', validate_default=True)
    device_id: DeviceId
    action: Action
    value: str = ''

    @field_validator('value', mode='before')
    @classmethod
    def normalize_value(cls, value: Any) -> str:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ValueError('value 必须为字符串或有限数值')
        return str(value).strip()

    @field_validator('value')
    @classmethod
    def validate_value(cls, value: str, info: ValidationInfo) -> str:
        action = info.data.get('action')
        if action == 'set_temperature':
            try:
                temperature = float(value)
            except (ValueError, OverflowError) as exc:
                raise ValueError('温度必须是数值') from exc
            if not math.isfinite(temperature) or not 16 <= temperature <= 30:
                raise ValueError('温度必须在 16 到 30°C 之间（含端点）')
            if not (temperature * 2).is_integer():
                raise ValueError('X200 温度步进必须为 0.5°C')
            return format(temperature, 'g')
        if action == 'set_mode' and value not in {'cool', 'heat', 'dry', 'fan'}:
            raise ValueError('模式必须为 cool/heat/dry/fan')
        if action in {'turn_on', 'turn_off'} and value:
            raise ValueError('开关动作不得携带 value')
        return value

    @model_validator(mode='after')
    def validate_capability(self) -> 'DeviceControlParams':
        if self.action in {'set_temperature', 'set_mode'} and not self.device_id.endswith('_ac'):
            raise ValueError('该设备不支持温度或空调模式设置')
        return self


def default_state() -> dict:
    timestamp = now_utc()
    return {
        'schema_version': 1, 'backend': 'json_simulator', 'updated_at': timestamp,
        'sensors': {
            'living_room': {'temperature': 28.5, 'humidity': 75.0, 'co2': 1250,
                            'online': True, 'timestamp': timestamp},
            'bedroom': {'temperature': 25.0, 'humidity': 55.0, 'co2': 750,
                        'online': True, 'timestamp': timestamp},
        },
        'devices': {
            'living_room_ac': {'room_name': 'living_room', 'online': True, 'power': False,
                               'mode': 'cool', 'target_temperature': 26.0, 'fault_code': ''},
            'bedroom_ac': {'room_name': 'bedroom', 'online': True, 'power': False,
                           'mode': 'cool', 'target_temperature': 26.0, 'fault_code': ''},
            'fresh_air_system': {'room_name': 'whole_home', 'online': True, 'power': False},
            'living_room_light': {'room_name': 'living_room', 'online': True, 'power': False},
        },
    }


class SmartHomeControlToolkit(Toolkit):
    def __init__(self, state_path: str | Path | None = None):
        super().__init__(name='smart_home_control', auto_register=False)
        path = Path(state_path or os.getenv('DEVICE_STATE_PATH', './tmp/device_state.json'))
        self.state_path = path if path.is_absolute() else ROOT / path
        self.register(self.get_sensor_telemetry)
        self.register(self.control_device)
        with STATE_LOCK:
            if not self.state_path.exists():
                self._write_state(default_state())

    def _read_state(self) -> dict:
        state = json.loads(self.state_path.read_text(encoding='utf-8'))
        if state.get('schema_version') != 1:
            raise ValueError('不支持的状态 schema_version')
        return state

    def _write_state(self, state: dict) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        state['updated_at'] = now_utc()
        fd, name = tempfile.mkstemp(prefix='state-', suffix='.json', dir=self.state_path.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(state, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.state_path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def get_sensor_telemetry(self, room_name: str) -> str:
        """读取 living_room 或 bedroom 的模拟温湿度、CO2、在线状态；未知房间拒绝。"""
        if room_name not in ROOMS:
            return json.dumps({'ok': False, 'error': 'unknown_room', 'allowed': list(ROOMS)})
        try:
            with STATE_LOCK:
                state = self._read_state()
            sensor = state['sensors'][room_name]
            # Never refresh timestamps on read: stale telemetry must remain detectable.
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(sensor['timestamp'])).total_seconds()
            valid = (
                sensor['online'] is True and 0 <= age <= 120
                and -10 <= float(sensor['temperature']) <= 60
                and 0 <= float(sensor['humidity']) <= 95
                and 400 <= float(sensor['co2']) <= 5000
            )
            devices = {k: v for k, v in state['devices'].items()
                       if v['room_name'] in {room_name, 'whole_home'}}
            return json.dumps({'ok': valid, 'backend': 'json_simulator', 'room_name': room_name,
                               **sensor, 'age_seconds': round(age, 2), 'devices': devices,
                               'error': None if valid else 'sensor_offline_stale_or_invalid'}, ensure_ascii=False)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return json.dumps({'ok': False, 'error': 'state_unavailable', 'detail': str(exc)}, ensure_ascii=False)

    def _dispatch_gateway(self, params: DeviceControlParams) -> dict:
        """Gateway seam: replace with authenticated HTTP/MQTT and device-level ACK.

        The supplied backend is a complete simulator. No network packets are sent.
        Real implementations must provide idempotency, timeout and acknowledgement handling.
        """
        return {'ok': True, 'transport': 'json_simulator', 'physical_device_commanded': False}

    def control_device(self, device_id: str, action: str, value: str = '') -> str:
        """校验设备与动作；温度仅 16~30°C，模式仅 cool/heat/dry/fan；返回 JSON 回执。"""
        try:
            params = DeviceControlParams(device_id=device_id, action=action, value=value)
        except ValidationError as exc:
            return json.dumps({'ok': False, 'blocked': True, 'error': 'validation_error',
                               'detail': str(exc)}, ensure_ascii=False)
        try:
            with STATE_LOCK:
                state = self._read_state()
                device = state['devices'][params.device_id]
                if not device['online']:
                    return json.dumps({'ok': False, 'blocked': True, 'error': 'device_offline'})
                if device.get('fault_code') and params.action != 'turn_off':
                    return json.dumps({'ok': False, 'blocked': True, 'error': 'active_fault'})
                receipt = self._dispatch_gateway(params)
                if not receipt.get('ok'):
                    return json.dumps(receipt, ensure_ascii=False)
                if params.action in {'turn_on', 'turn_off'}:
                    device['power'] = params.action == 'turn_on'
                elif params.action == 'set_temperature':
                    device['target_temperature'] = float(params.value)
                else:
                    device['mode'] = params.value
                device['updated_at'] = now_utc()
                self._write_state(state)
                return json.dumps({'ok': True, **receipt, 'command': params.model_dump(),
                                   'state': device}, ensure_ascii=False)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return json.dumps({'ok': False, 'error': 'state_or_gateway_error', 'detail': str(exc)}, ensure_ascii=False)
