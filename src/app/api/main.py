from fastapi import FastAPI

from app.api.routes.biometric_fl import router as biometric_fl_router


app = FastAPI(
    title="Explainable-FL-MFA API",
    version="0.1.0",
    description="HTTP control surface for the two-bank biometric federated workflow.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(biometric_fl_router, prefix="/fl/biometric", tags=["biometric FL"])


def main() -> None:
    import uvicorn

    uvicorn.run("app.api.main:app", host="0.0.0.0", port=8000)