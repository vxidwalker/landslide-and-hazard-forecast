"""
Alert service — Twilio voice call (primary) + SMS (best-effort).

Twilio TRIAL accounts:
  * Voice: inline TwiML is rejected — a hosted TwiML URL is required. We use
    config.TWILIO_TWIML_URL (defaults to Twilio's public demo TwiML, which needs
    zero setup). The call rings the verified number.
  * SMS: free-form bodies are rejected (error 572006 — "trial accounts can only
    use predefined SMS templates"). We still attempt it; if a Messaging Service +
    Content template are configured we use those, otherwise the SMS is reported
    as skipped and the alert still succeeds on the voice leg.

An alert is a SUCCESS if EITHER the call or the SMS goes through. Never raises.
"""
import asyncio
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Dict, Optional
from xml.sax.saxutils import escape as xml_escape

from ..core.config import config

logger = logging.getLogger(__name__)

_TRIAL_SMS_BLOCK = "572006"  # "Trial accounts can only use predefined SMS templates"


class AlertService:
    def __init__(self):
        self.initialized = False
        self.client = None
        self.last_error = None
        self._history = []
        self._sent_count = 0          # lifetime, not just what fits in _history
        # Cooldown bookkeeping: {cell_key: monotonic_ts_of_last_dispatch}
        self._last_dispatch: Dict[str, float] = {}
        self._cooldown_lock = threading.Lock()

        creds = [config.TWILIO_ACCOUNT_SID, config.TWILIO_AUTH_TOKEN,
                 config.TWILIO_PHONE_NUMBER, config.ALERT_PHONE_NUMBER]
        if all(creds):
            try:
                from twilio.rest import Client
                self.client = Client(config.TWILIO_ACCOUNT_SID, config.TWILIO_AUTH_TOKEN)
                self.initialized = True
                logger.info("✅ Twilio alert system initialised (LIVE)")
            except Exception as e:  # noqa: BLE001
                self.last_error = str(e)
                logger.error(f"Twilio init error — MOCK mode: {e}")
        else:
            logger.warning("Twilio creds incomplete — alert service in MOCK mode")

    @property
    def mode(self) -> str:
        return "live" if self.initialized else "mock"

    # -------------------------------------------------------------- cooldown
    def _cooldown_key(self, latitude: Optional[float], longitude: Optional[float]) -> str:
        if latitude is None or longitude is None:
            return "global"
        cell = max(1e-6, config.ALERT_COOLDOWN_CELL_DEG)
        return f"{round(latitude / cell)}_{round(longitude / cell)}"

    def cooldown_remaining(self, latitude: Optional[float] = None,
                           longitude: Optional[float] = None) -> float:
        """Seconds until an automatic alert for this cell may fire again."""
        key = self._cooldown_key(latitude, longitude)
        with self._cooldown_lock:
            last = self._last_dispatch.get(key)
        if last is None:
            return 0.0
        return max(0.0, config.ALERT_COOLDOWN_S - (time.monotonic() - last))

    def _mark_dispatched(self, latitude: Optional[float], longitude: Optional[float]):
        key = self._cooldown_key(latitude, longitude)
        with self._cooldown_lock:
            self._last_dispatch[key] = time.monotonic()
            # Bound the map — one entry per ~5 km cell ever visited would grow
            # without limit on a long-running server.
            if len(self._last_dispatch) > 4096:
                cutoff = time.monotonic() - config.ALERT_COOLDOWN_S
                self._last_dispatch = {
                    k: v for k, v in self._last_dispatch.items() if v > cutoff
                }

    # ------------------------------------------------------------------ send
    async def send_alert(self, message: str, risk_level: str = "MEDIUM",
                         include_call: bool = True,
                         include_sms: bool = True,
                         latitude: Optional[float] = None,
                         longitude: Optional[float] = None,
                         respect_cooldown: bool = False) -> Dict:
        """
        Dispatch an alert. Never raises.

        `respect_cooldown` is set by the AUTOMATIC path (/predict/user-location):
        a client polling its GPS position used to place a phone call on every
        single fix that came back SEVERE. Manual dispatch from the Alerts page is
        never throttled.

        The Twilio SDK is synchronous, so the network calls run in a worker
        thread — they used to block the event loop for the whole round trip,
        stalling every other request the server was serving.
        """
        if respect_cooldown:
            remaining = self.cooldown_remaining(latitude, longitude)
            if remaining > 0:
                logger.info(f"Auto-alert suppressed — {remaining:.0f}s left in cooldown")
                return {
                    "success": False, "skipped": True, "reason": "cooldown",
                    "cooldown_remaining_s": round(remaining),
                    "mode": self.mode, "risk_level": risk_level,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

        result = await asyncio.to_thread(
            self._send_blocking, message, risk_level, include_call, include_sms
        )
        if result.get("success"):
            self._mark_dispatched(latitude, longitude)
        return result

    def _send_blocking(self, message: str, risk_level: str, include_call: bool,
                       include_sms: bool = True) -> Dict:
        ts = datetime.now(timezone.utc).isoformat()
        body = (message or "Landslide Early Warning System alert")[:1500]
        result = {
            "success": False, "mode": self.mode, "message": body,
            "risk_level": risk_level, "timestamp": ts,
            "voice": {"attempted": False}, "sms": {"attempted": False},
        }

        if not self.initialized:
            logger.warning(f"[MOCK ALERT] ({risk_level}) {body}")
            result["detail"] = "Twilio not configured — logged only"
            self._remember(result)
            return result

        # ---- 1. Voice call (primary, reliable on trial via hosted TwiML URL) ----
        if include_call:
            result["voice"]["attempted"] = True
            try:
                call = self.client.calls.create(
                    url=config.TWILIO_TWIML_URL,
                    from_=config.TWILIO_PHONE_NUMBER,
                    to=config.ALERT_PHONE_NUMBER,
                )
                result["voice"].update(success=True, sid=call.sid, status=call.status)
                result["call_sid"] = call.sid
                result["success"] = True
                logger.info(f"✅ Voice call placed: {call.sid} ({call.status})")
            except Exception as e:  # noqa: BLE001
                result["voice"].update(success=False, detail=str(e)[:300])
                self.last_error = str(e)
                logger.error(f"Twilio call error: {e}")

        # ---- 2. SMS (best-effort) ----
        # Honour include_sms. The API accepted the flag but never passed it
        # down, so "no SMS" still texted the duty phone — including from the
        # test suite, whose dispatches all set include_sms=False.
        if not include_sms:
            if not result["success"]:
                result["detail"] = "No channel requested (include_call and include_sms both off)" \
                    if not include_call else "Voice call failed — see voice field"
            self._remember(result)
            return result
        result["sms"]["attempted"] = True
        try:
            kwargs = {"to": config.ALERT_PHONE_NUMBER}
            if config.TWILIO_MESSAGING_SERVICE_SID and config.TWILIO_SMS_CONTENT_SID:
                kwargs["messaging_service_sid"] = config.TWILIO_MESSAGING_SERVICE_SID
                kwargs["content_sid"] = config.TWILIO_SMS_CONTENT_SID
            else:
                kwargs["from_"] = config.TWILIO_PHONE_NUMBER
                kwargs["body"] = body
            sms = self.client.messages.create(**kwargs)
            result["sms"].update(success=True, sid=sms.sid, status=sms.status)
            result["sms_sid"] = sms.sid
            result["success"] = True
            logger.info(f"✅ SMS sent: {sms.sid}")
        except Exception as e:  # noqa: BLE001
            code = getattr(e, "code", None)
            if str(code) == _TRIAL_SMS_BLOCK:
                msg = ("SMS skipped — Twilio trial accounts can't send free-form SMS. "
                       "Upgrade the account, or set TWILIO_MESSAGING_SERVICE_SID + "
                       "TWILIO_SMS_CONTENT_SID for a templated message.")
                result["sms"].update(success=False, skipped=True, reason=msg)
                logger.warning(msg)
            else:
                result["sms"].update(success=False, detail=str(e)[:300])
                self.last_error = str(e)
                logger.error(f"Twilio SMS error: {e}")

        if not result["success"]:
            result["detail"] = "Both voice and SMS failed — see voice/sms fields"
        self._remember(result)
        return result

    # ------------------------------------------------------- rerouted call
    async def call_rerouted(self, spoken: str, meta: Dict) -> Dict:
        """
        Voice call to the configured ALERT_PHONE_NUMBER carrying a spoken
        message (e.g. 'meant for Sikkim SDMA ... rerouted to you'). LEWS never
        dials the authority itself. Never raises.
        """
        return await asyncio.to_thread(self._call_rerouted_blocking, spoken, meta)

    def _call_rerouted_blocking(self, spoken: str, meta: Dict) -> Dict:
        ts = datetime.now(timezone.utc).isoformat()
        text = (spoken or "Landslide Early Warning System call")[:1200]
        result = {
            "success": False, "mode": self.mode, "kind": "rerouted_call", "timestamp": ts,
            "spoken": text, "rerouted_to": _mask_phone(config.ALERT_PHONE_NUMBER) if self.initialized else None,
            "intended": meta.get("intended"), "risk_level": meta.get("risk_level"),
            "voice": {"attempted": False},
        }
        if not self.initialized:
            logger.warning(f"[MOCK REROUTED CALL] {text}")
            result["detail"] = "Twilio not configured — logged only"
            self._remember(result)
            return result

        result["voice"]["attempted"] = True
        twiml = (f'<Response><Say voice="alice" language="en-IN">{xml_escape(text)}</Say>'
                 f'<Pause length="1"/><Say voice="alice" language="en-IN">Repeating. {xml_escape(text)}</Say></Response>')
        try:
            call = self.client.calls.create(twiml=twiml, from_=config.TWILIO_PHONE_NUMBER,
                                            to=config.ALERT_PHONE_NUMBER)
            result["voice"].update(success=True, sid=call.sid, status=call.status, message="spoken (inline TwiML)")
        except Exception as e:  # noqa: BLE001
            status = getattr(e, "status", None)
            result["voice"]["inline_error"] = str(e)[:300]
            if status in (401, 403):
                # Account problem (expired trial, bad credentials): retrying cannot help.
                result["voice"].update(success=False, detail=str(e)[:300])
                self.last_error = str(e)
                logger.error(f"Twilio rerouted call error: {e}")
            else:
                # Trial accounts reject inline TwiML: ring the phone with the
                # hosted TwiML instead (the spoken text is then the hosted one).
                try:
                    call = self.client.calls.create(url=config.TWILIO_TWIML_URL, from_=config.TWILIO_PHONE_NUMBER,
                                                    to=config.ALERT_PHONE_NUMBER)
                    result["voice"].update(success=True, sid=call.sid, status=call.status,
                                           message="hosted TwiML fallback (the custom message was rejected)")
                except Exception as e2:  # noqa: BLE001
                    result["voice"].update(success=False, detail=str(e2)[:300])
                    self.last_error = str(e2)
                    logger.error(f"Twilio rerouted call error: {e2}")
        if result["voice"].get("success"):
            result["success"] = True
            result["call_sid"] = result["voice"]["sid"]
            logger.info(f"✅ Rerouted call placed: {result['call_sid']}")
        else:
            result["detail"] = result["voice"].get("detail")
        self._remember(result)
        return result

    def _remember(self, rec: Dict):
        if rec.get("success"):
            self._sent_count += 1
        self._history.insert(0, rec)
        self._history = self._history[:50]

    def status(self) -> Dict:
        return {
            "mode": self.mode,
            "configured": self.initialized,
            # Never echo the full destination number to the browser.
            "to": _mask_phone(config.ALERT_PHONE_NUMBER) if self.initialized else None,
            "voice_twiml_configured": bool(config.TWILIO_TWIML_URL),
            "sms_templated": bool(config.TWILIO_MESSAGING_SERVICE_SID and config.TWILIO_SMS_CONTENT_SID),
            "last_error": self.last_error,
            # Lifetime count — this used to scan the 50-entry history, so it
            # silently stopped counting past the 50th alert.
            "sent_count": self._sent_count,
            "cooldown_s": config.ALERT_COOLDOWN_S,
            "auto_alert_levels": list(config.ALERT_LEVELS),
            "auto_alert_enabled": config.AUTO_ALERT_ON_HIGH_RISK,
        }

    def history(self, limit: int = 20) -> list:
        return self._history[:max(0, limit)]


def _mask_phone(number: Optional[str]) -> Optional[str]:
    if not number:
        return None
    tail = number[-4:]
    return f"{'*' * max(0, len(number) - 4)}{tail}"


# Process-wide singleton.
alert_service = AlertService()
