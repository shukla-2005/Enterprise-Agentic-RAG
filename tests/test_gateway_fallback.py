import httpx
import unittest
from unittest.mock import Mock

from openai import APIStatusError

from app.gateway.client import call_with_groq_fallback


def api_error(status_code):
    request = httpx.Request("POST", "https://api.portkey.ai/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return APIStatusError("Gateway request failed", response=response, body={})


class GatewayFallbackTests(unittest.TestCase):
    def test_unauthorized_gateway_uses_direct_groq(self):
        portkey_call = Mock(side_effect=api_error(401))
        groq_call = Mock(return_value="answer")

        result, used_fallback = call_with_groq_fallback(
            portkey_call, groq_call, "planner"
        )

        self.assertEqual(result, "answer")
        self.assertTrue(used_fallback)
        groq_call.assert_called_once_with()

    def test_vendored_authentication_error_uses_direct_groq(self):
        error = RuntimeError("Portkey authentication failed")
        error.status_code = 401
        portkey_call = Mock(side_effect=error)
        groq_call = Mock(return_value="answer")

        result, used_fallback = call_with_groq_fallback(
            portkey_call, groq_call, "responder"
        )

        self.assertEqual(result, "answer")
        self.assertTrue(used_fallback)
        groq_call.assert_called_once_with()

    def test_non_authentication_gateway_failure_is_not_hidden(self):
        portkey_call = Mock(side_effect=api_error(503))
        groq_call = Mock(return_value="fallback")

        with self.assertRaises(APIStatusError):
            call_with_groq_fallback(portkey_call, groq_call, "planner")

        groq_call.assert_not_called()

    def test_successful_gateway_call_does_not_use_fallback(self):
        portkey_call = Mock(return_value="answer")
        groq_call = Mock(return_value="fallback")

        result, used_fallback = call_with_groq_fallback(
            portkey_call, groq_call, "planner"
        )

        self.assertEqual(result, "answer")
        self.assertFalse(used_fallback)
        groq_call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
