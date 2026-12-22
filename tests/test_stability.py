"""Behaviour seen against the live EIRC API: slow backend, expired sessions, outages."""

import logging
import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp
from helpers import UpdateFailed, account, api, coordinator, make_coordinator, meters, sensor

URL = "https://example.invalid/api"


def client():
    result = api.EIRCApiClient(SimpleNamespace(session=None), "user", "password")
    result._session_cookie = "cookie"
    result._token_auth = "auth"
    result._token_verify = "verify"
    return result


class ApiStability(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = client()
        sleep = patch.object(api.asyncio, "sleep", new_callable=AsyncMock)
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    async def test_backend_timeout_reported_as_400_code_408_is_retried_for_reads(self):
        self.client._execute_request = AsyncMock(
            side_effect=[api.EircApiResponseError(400, "408"), ["ok"]]
        )
        self.assertEqual(await self.client._api_request("get", URL), ["ok"])

    async def test_backend_timeout_is_never_replayed_for_writes(self):
        self.client._execute_request = AsyncMock(
            side_effect=api.EircApiResponseError(400, "408")
        )
        with self.assertRaises(api.EircApiResponseError):
            await self.client._api_request("post", URL)
        self.assertEqual(self.client._execute_request.await_count, 1)

    async def test_server_error_while_renewing_the_session_is_retried(self):
        self.client._execute_request = AsyncMock(
            side_effect=[api.EircApiResponseError(401), ["ok"]]
        )
        self.client.authenticate = AsyncMock(
            side_effect=[api.EircApiResponseError(500), None]
        )
        self.assertEqual(await self.client._api_request("get", URL), ["ok"])

    async def test_connection_loss_while_renewing_the_session_is_an_api_error(self):
        self.client._execute_request = AsyncMock(
            side_effect=api.EircApiResponseError(401)
        )
        self.client.authenticate = AsyncMock(
            side_effect=aiohttp.ClientConnectionError("down")
        )
        with self.assertRaises(api.EircApiClientError):
            await self.client._api_request("get", URL)

    async def test_truncated_response_is_retried(self):
        self.client._execute_request = AsyncMock(
            side_effect=[aiohttp.ClientPayloadError("cut"), ["ok"]]
        )
        self.assertEqual(await self.client._api_request("get", URL), ["ok"])

    async def test_all_retries_fit_into_the_request_budget(self):
        waits = sum(
            api.INITIAL_BACKOFF * api.BACKOFF_MULTIPLIER**n
            for n in range(api.MAX_RETRIES - 1)
        )
        self.assertLess(waits, api.API_REQUEST_TIMEOUT)


class CoordinatorStability(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.coordinator = make_coordinator()
        self.client = self.coordinator.client
        self.client.get_accounts = AsyncMock(return_value=[account()])
        self.client.get_meters_info = AsyncMock(return_value=meters())
        self.client.get_account_balance = AsyncMock(
            return_value={"balance": 1.0, "bill_id": "bill"}
        )

    async def refresh(self):
        """Mimic how HA stores the outcome of a refresh."""
        try:
            self.coordinator.data = await self.coordinator._async_update_data()
            self.coordinator.last_update_success = True
        except UpdateFailed:
            self.coordinator.last_update_success = False

    def meter(self):
        data = self.coordinator.data["test-tenancy-a"]
        meter = data["meters"][0]
        return sensor.EIRCMeterSensor(
            self.coordinator, data, meter, meter["indications"][0]
        )

    def test_update_budget_covers_every_request(self):
        self.assertGreaterEqual(
            coordinator.UPDATE_TIMEOUT, 3 * api.API_REQUEST_TIMEOUT
        )

    def test_monthly_data_is_not_polled_every_few_minutes(self):
        self.assertGreaterEqual(coordinator.SCAN_INTERVAL, timedelta(hours=1))

    async def test_failed_refresh_keeps_the_last_reading(self):
        await self.refresh()
        entity = self.meter()
        self.client.get_meters_info.side_effect = api.EircApiResponseError(500)
        await self.refresh()
        self.assertTrue(entity.available)
        self.assertEqual(entity.native_value, 100)
        self.client.get_accounts.side_effect = api.EircApiClientError("down")
        await self.refresh()
        self.assertTrue(entity.available)

    async def test_reading_expires_when_eirc_stays_down(self):
        await self.refresh()
        entity = self.meter()
        self.client.get_accounts.side_effect = api.EircApiClientError("down")
        await self.refresh()
        self.coordinator.last_success["test-tenancy-a"]["meters"] = datetime.now(
            UTC
        ) - timedelta(days=30)
        self.assertFalse(entity.available)

    async def test_interval_shortens_after_a_failure_and_returns(self):
        await self.refresh()
        normal = self.coordinator.update_interval
        self.client.get_meters_info.side_effect = api.EircApiResponseError(500)
        await self.refresh()
        self.assertLess(self.coordinator.update_interval, normal)
        self.client.get_meters_info.side_effect = None
        await self.refresh()
        self.assertEqual(self.coordinator.update_interval, normal)

    async def test_long_outage_does_not_repeat_warnings(self):
        await self.refresh()
        self.client.get_meters_info.side_effect = api.EircApiResponseError(500)
        with self.assertLogs(coordinator._LOGGER, logging.INFO) as logs:
            for _ in range(10):
                await self.refresh()
        self.assertEqual(len([r for r in logs.records if r.levelno >= 30]), 1)


if __name__ == "__main__":
    unittest.main()
