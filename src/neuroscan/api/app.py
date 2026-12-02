"""FastAPI application factory for NeuroScan."""

import logging
import uuid

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from neuroscan.api.config import APISettings, load_api_settings
from neuroscan.api.lifecycle import ModelState, lifespan
from neuroscan.api.routes import router
from neuroscan.api.schemas import ErrorResponse

logger = logging.getLogger(__name__)


def create_app(settings: APISettings | None = None) -> FastAPI:
    """Create and configure the NeuroScan FastAPI application."""
    resolved_settings = settings or load_api_settings()

    app = FastAPI(
        title=resolved_settings.service_name,
        version=resolved_settings.version,
        description=(
            "Educational brain MRI analysis and explainability API. "
            "Not for clinical diagnosis or patient care."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.model_state = ModelState()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        request_id = str(uuid.uuid4())
        logger.exception(
            "Unhandled API error request_id=%s method=%s path=%s",
            request_id,
            request.method,
            request.url.path,
            exc_info=exc,
        )
        body = ErrorResponse(
            request_id=request_id,
            error="internal_server_error",
            detail="An unexpected internal error occurred.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(),
        )

    app.include_router(router)
    return app
