"""Проверки авторизации и ограничения параллельных обращений Reader."""
import asyncio
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jina_access import ReaderAccess, ReaderLimiter, headers, required_keys, retry_delay

class ReaderTests(unittest.IsolatedAsyncioTestCase):
    async def test_authenticated_429_routes_the_retry(self):
        from tools.web_tools import _extract_text_from_url_async

        limited = Mock(status=429, headers={"Retry-After": "120"})
        limited.read = AsyncMock(return_value=b"")
        success = Mock(status=200)
        success.text = AsyncMock(return_value="Example Domain")
        contexts = []
        for response in [limited, success]:
            context = AsyncMock()
            context.__aenter__.return_value = response
            contexts.append(context)
        session = Mock()
        session.get.side_effect = contexts
        router = Mock(
            acquire=AsyncMock(return_value=("JINA_API_KEY", {"Authorization": "Bearer test-key"})),
        )
        router.retry.side_effect = [True, False]

        with patch.dict(os.environ, JINA_READER_MODE="authenticated", JINA_API_KEY="test-key"), \
                patch("tools.web_tools.reader_access", router):
            result = await _extract_text_from_url_async("https://example.com", session)

        self.assertEqual(result[0], "Example Domain")
        self.assertEqual(router.acquire.await_count, 2)
        router.retry.assert_any_call("JINA_API_KEY", 429, "120")

    async def test_second_key_handles_cooldown_and_exhausted_primary(self):

        clock = [0.0]
        async def sleep(seconds):
            clock[0] += seconds

        router = ReaderAccess(ReaderLimiter())
        credentials = {"JINA_READER_MODE": "authenticated", "JINA_API_KEY": "one", "JINA_API_KEY_2": "two"}
        with patch.dict(os.environ, credentials), \
                patch("jina_access.time.monotonic", side_effect=lambda: clock[0]), \
                patch("jina_access.asyncio.sleep", side_effect=sleep):
            name, _ = await router.acquire()
            self.assertEqual(name, "JINA_API_KEY")
            self.assertTrue(router.retry(name, 429, "120"))
            name, request_headers = await router.acquire()
            self.assertEqual(name, "JINA_API_KEY_2")
            self.assertEqual(request_headers["Authorization"], "Bearer two")
            self.assertGreaterEqual(clock[0], 3.1)
            router.retry(name, 429, "120")
            name, _ = await router.acquire()
            self.assertEqual(name, "JINA_API_KEY")
            self.assertGreaterEqual(clock[0], 120)
            self.assertTrue(router.retry(name, 402))
            name, _ = await router.acquire()
            self.assertEqual(name, "JINA_API_KEY_2")
            self.assertFalse(router.retry(name, 402))
            from service_access import ServiceAccessError
            with self.assertRaises(ServiceAccessError):
                await router.acquire()

    def test_anonymous_never_sends_existing_key(self):
        with patch.dict(os.environ, {'JINA_READER_MODE':'anonymous', 'JINA_API_KEY':'unused'}):
            self.assertNotIn('Authorization', headers('unused'))
            self.assertEqual(required_keys(), ('SERPER_API_KEY',))

    def test_authenticated_preserves_key(self):
        with patch.dict(os.environ, {'JINA_READER_MODE':'authenticated'}):
            self.assertEqual(headers('test')['Authorization'], 'Bearer test')

    async def test_concurrent_requests_are_spaced_and_cooldown_shared(self):
        clock=[0.0]
        async def sleep(seconds):
            clock[0]+=seconds
        limiter=ReaderLimiter()
        with patch('jina_access.time.monotonic', side_effect=lambda:clock[0]), patch('jina_access.asyncio.sleep', side_effect=sleep):
            await asyncio.gather(*(limiter.acquire() for _ in range(21)))
            self.assertGreaterEqual(clock[0], 60)
            limiter.defer(120)
            before=clock[0]
            await limiter.acquire()
            self.assertGreaterEqual(clock[0]-before,120)
        self.assertEqual(retry_delay('120'),120)
        self.assertEqual(retry_delay('invalid'),60)
