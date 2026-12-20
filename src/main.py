"""tensor-console-145 FastAPI application."""

from fastapi import FastAPI

from src.api.tensor_routes import router as tensor_router

app = FastAPI(
    title="tensor-console-145",
    description="AI/ML tensor inspection console",
    version="0.1.0",
)

app.include_router(tensor_router)


@app.get("/")
async def root():
    """Root endpoint returning service info."""
    return {"message": "tensor-console-145 API", "version": "0.1.0"}
