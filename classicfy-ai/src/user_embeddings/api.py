"""FastAPI entry point for backend snapshot calculations."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .calculator import CalculationError, calculate
from .schemas import CalculationRequest, CalculationResponse, ErrorResponse

app = FastAPI(title="ClassicFy User Embeddings", version="0.1.0")


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, _error: RequestValidationError) -> JSONResponse:
    # Pydantic's default error includes submitted values, including full vectors.
    return JSONResponse(status_code=422, content={"detail": "invalid calculation request"})


@app.exception_handler(CalculationError)
async def invalid_calculation(_request: Request, _error: CalculationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": "calculated vector cannot be normalized"})


@app.exception_handler(Exception)
async def internal_error(_request: Request, _error: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "internal calculation error"})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/user-embeddings/calculate", response_model=CalculationResponse,
          responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
def calculate_embeddings(request: CalculationRequest) -> CalculationResponse:
    return calculate(request)
