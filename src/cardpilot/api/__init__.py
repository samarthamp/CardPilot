"""The local demo of the copilot: a FastAPI ``POST /ask`` server-sent-event stream
(:mod:`cardpilot.api.app`) over a UI-independent service layer (:mod:`cardpilot.api.service`),
and the HTTP client the Streamlit chat app uses (:mod:`cardpilot.api.client`). Local only: it
binds to 127.0.0.1 and is never hosted publicly."""
