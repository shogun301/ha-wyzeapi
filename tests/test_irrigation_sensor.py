"""Tests for Wyze irrigation diagnostic sensors."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.update_coordinator import UpdateFailed
from wyzeapy.exceptions import AccessTokenError, LoginError, UnknownApiError
from wyzeapy.services.irrigation_service import IrrigationRun

from custom_components.wyzeapi.const import CONF_CLIENT, DOMAIN
from custom_components.wyzeapi.coordinator import WyzeIrrigationRunCoordinator
from custom_components.wyzeapi.sensor import (
    WyzeIrrigationActiveZone,
    WyzeIrrigationRemainingTime,
    WyzeIrrigationRSSI,
    WyzeIrrigationStatus,
    async_setup_entry,
)


@pytest.fixture
def irrigation() -> SimpleNamespace:
    """Return a representative irrigation device."""
    return SimpleNamespace(
        mac="AA:BB:CC:DD:EE:FF",
        nickname="Test Sprinkler",
        product_model="BS_WK1",
        sn="TEST123456",
        RSSI=-65,
        IP="192.0.2.10",
        ssid="Test Network",
    )


@pytest.fixture
def irrigation_service() -> SimpleNamespace:
    """Return the service methods used by irrigation sensors."""
    return SimpleNamespace(
        update_device_props=Mock(
            side_effect=AssertionError(
                "the callback must not start another asynchronous update"
            )
        ),
        unregister_updater=Mock(),
        get_irrigations=AsyncMock(return_value=[]),
        update=AsyncMock(),
        get_current_run=AsyncMock(return_value=None),
    )


def runtime_coordinator(
    irrigation: SimpleNamespace,
    irrigation_service: SimpleNamespace,
    run: IrrigationRun | None,
) -> WyzeIrrigationRunCoordinator:
    """Return a coordinator with a completed runtime refresh."""
    coordinator = WyzeIrrigationRunCoordinator(
        Mock(), Mock(), irrigation_service, irrigation
    )
    coordinator.data = run
    coordinator.last_update_success = True
    return coordinator


def test_update_callback_uses_completed_irrigation_update(
    irrigation: SimpleNamespace, irrigation_service: SimpleNamespace
) -> None:
    """The updater callback caches its completed model without another API call."""
    sensor = WyzeIrrigationRSSI(irrigation_service, irrigation)
    sensor.async_schedule_update_ha_state = Mock()
    updated = SimpleNamespace(**vars(irrigation))
    updated.RSSI = -52

    sensor.async_update_callback(updated)

    assert sensor._device is updated
    assert sensor.native_value == -52
    irrigation_service.update_device_props.assert_not_called()
    sensor.async_schedule_update_ha_state.assert_called_once_with()


@pytest.mark.asyncio
async def test_remove_after_update_unregisters_device_model(
    irrigation: SimpleNamespace, irrigation_service: SimpleNamespace
) -> None:
    """Removal unregisters the device model rather than a coroutine."""
    sensor = WyzeIrrigationRSSI(irrigation_service, irrigation)
    sensor.async_schedule_update_ha_state = Mock()
    updated = SimpleNamespace(**vars(irrigation))
    sensor.async_update_callback(updated)

    await sensor.async_will_remove_from_hass()

    irrigation_service.unregister_updater.assert_called_once_with(updated)


@pytest.mark.asyncio
async def test_setup_entry_adds_one_shared_runtime_sensor_set(
    irrigation: SimpleNamespace, irrigation_service: SimpleNamespace
) -> None:
    """One controller creates three runtime entities from one API refresh."""

    def service_future(service: SimpleNamespace) -> asyncio.Future:
        future = asyncio.get_running_loop().create_future()
        future.set_result(service)
        return future

    empty_lock_service = SimpleNamespace(get_locks=AsyncMock(return_value=[]))
    empty_camera_service = SimpleNamespace(get_cameras=AsyncMock(return_value=[]))
    empty_switch_service = SimpleNamespace(get_switches=AsyncMock(return_value=[]))
    empty_air_service = SimpleNamespace(get_air_purifiers=AsyncMock(return_value=[]))
    irrigation_service.get_irrigations.return_value = [irrigation]
    irrigation_service.update.return_value = irrigation
    irrigation_service.get_current_run.return_value = IrrigationRun(
        1, "Front Yard", 1000, 1120, "Morning", "FIXED"
    )
    client = SimpleNamespace(
        lock_service=service_future(empty_lock_service),
        camera_service=service_future(empty_camera_service),
        switch_usage_service=service_future(empty_switch_service),
        irrigation_service=service_future(irrigation_service),
        air_purifier_service=service_future(empty_air_service),
    )
    config_entry = Mock(entry_id="entry-id")
    hass = SimpleNamespace(
        data={DOMAIN: {config_entry.entry_id: {CONF_CLIENT: client}}},
        is_stopping=False,
    )
    async_add_entities = Mock()

    await async_setup_entry(hass, config_entry, async_add_entities)

    diagnostic_entities = async_add_entities.call_args_list[0].args[0]
    runtime_entities = async_add_entities.call_args_list[1].args[0]
    assert len(diagnostic_entities) == 3
    assert [type(entity) for entity in runtime_entities] == [
        WyzeIrrigationStatus,
        WyzeIrrigationActiveZone,
        WyzeIrrigationRemainingTime,
    ]
    assert len({id(entity.coordinator) for entity in runtime_entities}) == 1
    irrigation_service.update.assert_awaited_once_with(irrigation)
    irrigation_service.get_current_run.assert_awaited_once_with(irrigation)


@pytest.mark.asyncio
async def test_runtime_coordinator_fetches_current_run_once(
    irrigation: SimpleNamespace, irrigation_service: SimpleNamespace
) -> None:
    """A shared coordinator makes one public runtime request per refresh."""
    run = IrrigationRun(1, "Front Yard", 1000, 1120, "Morning", "FIXED")
    irrigation_service.get_current_run.return_value = run
    coordinator = WyzeIrrigationRunCoordinator(
        Mock(), Mock(), irrigation_service, irrigation
    )

    assert await coordinator._async_update_data() is run
    irrigation_service.get_current_run.assert_awaited_once_with(irrigation)


@pytest.mark.asyncio
async def test_runtime_coordinator_wraps_provider_failure(
    irrigation: SimpleNamespace, irrigation_service: SimpleNamespace
) -> None:
    """Provider failures become coordinator update failures."""
    irrigation_service.get_current_run.side_effect = UnknownApiError("provider error")
    coordinator = WyzeIrrigationRunCoordinator(
        Mock(), Mock(), irrigation_service, irrigation
    )

    with pytest.raises(UpdateFailed, match="Unable to update sprinkler runtime"):
        await coordinator._async_update_data()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [AccessTokenError("expired token"), LoginError("login failed")],
    ids=["access-token", "login"],
)
async def test_runtime_coordinator_requests_reauthentication(
    irrigation: SimpleNamespace,
    irrigation_service: SimpleNamespace,
    error: Exception,
) -> None:
    """Authentication failures request Home Assistant reauthentication."""
    irrigation_service.get_current_run.side_effect = error
    coordinator = WyzeIrrigationRunCoordinator(
        Mock(), Mock(), irrigation_service, irrigation
    )

    with pytest.raises(ConfigEntryAuthFailed):
        await coordinator._async_update_data()


def test_runtime_entities_share_coordinator_and_map_active_run(
    irrigation: SimpleNamespace, irrigation_service: SimpleNamespace, monkeypatch
) -> None:
    """All runtime entities share one coordinator and expose typed run data."""
    run = IrrigationRun(2, "Back Yard", 1000, 1120, "Morning", "FIXED")
    coordinator = runtime_coordinator(irrigation, irrigation_service, run)
    status = WyzeIrrigationStatus(coordinator)
    zone = WyzeIrrigationActiveZone(coordinator)
    remaining = WyzeIrrigationRemainingTime(coordinator)
    monkeypatch.setattr("custom_components.wyzeapi.sensor.time", lambda: 1100)

    assert status.coordinator is coordinator
    assert zone.coordinator is coordinator
    assert remaining.coordinator is coordinator
    assert status.unique_id == f"{irrigation.mac}-watering-status"
    assert status.native_value == "watering"
    assert zone.unique_id == f"{irrigation.mac}-active-zone"
    assert zone.native_value == "Back Yard"
    assert zone.extra_state_attributes == {"zone_number": 2}
    assert remaining.unique_id == f"{irrigation.mac}-watering-remaining"
    assert remaining.native_value == 20


def test_runtime_entities_map_idle_and_missing_metadata(
    irrigation: SimpleNamespace, irrigation_service: SimpleNamespace
) -> None:
    """Idle and incomplete runs do not invent zone or timer data."""
    coordinator = runtime_coordinator(irrigation, irrigation_service, None)
    assert WyzeIrrigationStatus(coordinator).native_value == "idle"
    assert WyzeIrrigationActiveZone(coordinator).native_value is None
    assert WyzeIrrigationActiveZone(coordinator).extra_state_attributes == {}
    assert WyzeIrrigationRemainingTime(coordinator).native_value is None

    coordinator.last_update_success = False
    assert WyzeIrrigationStatus(coordinator).available is False
    assert WyzeIrrigationActiveZone(coordinator).available is False
    assert WyzeIrrigationRemainingTime(coordinator).available is False

    coordinator.data = IrrigationRun(3, None, None, None, None, "MANUAL")
    assert WyzeIrrigationActiveZone(coordinator).native_value == "Zone 3"
    assert WyzeIrrigationRemainingTime(coordinator).native_value is None


def test_remaining_time_clamps_expired_run_to_zero(
    irrigation: SimpleNamespace, irrigation_service: SimpleNamespace, monkeypatch
) -> None:
    """A stale end timestamp never produces a negative duration."""
    coordinator = runtime_coordinator(
        irrigation,
        irrigation_service,
        IrrigationRun(1, "Front Yard", 1000, 1050, "Morning", "FIXED"),
    )
    monkeypatch.setattr("custom_components.wyzeapi.sensor.time", lambda: 1100)

    assert WyzeIrrigationRemainingTime(coordinator).native_value == 0
