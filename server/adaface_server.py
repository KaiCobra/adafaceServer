"""AdaFace embedding HTTP server.

Exposes a simple FastAPI service that takes one or more face images and
returns the corresponding AdaFace embedding vectors.
"""
from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import sys
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

# Make sure we can import the project's `net` and `face_alignment` modules
# regardless of the current working directory the server is started from.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import net  # noqa: E402
from face_alignment import align  # noqa: E402

logger = logging.getLogger("adaface_server")

ADAFACE_MODELS = {
    # architecture name -> default checkpoint relative to the project root
    "ir_50": os.path.join(PROJECT_ROOT, "adaface_weight", "adaface_ir50_casia.ckpt"),
}


def load_pretrained_model(architecture: str = "ir_50",
                          checkpoint_path: Optional[str] = None,
                          device: str = "cuda:0") -> torch.nn.Module:
    if architecture not in ADAFACE_MODELS:
        raise ValueError(f"unknown architecture {architecture!r}; "
                         f"expected one of {list(ADAFACE_MODELS)}")
    ckpt = checkpoint_path or ADAFACE_MODELS[architecture]
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    model = net.build_model(architecture)
    statedict = torch.load(ckpt, map_location="cpu")["state_dict"]
    model_statedict = {k[6:]: v for k, v in statedict.items() if k.startswith("model.")}
    model.load_state_dict(model_statedict)
    model.eval()
    model.to(device)
    return model


def to_input(pil_rgb_image: Image.Image) -> torch.Tensor:
    """Convert an aligned RGB PIL image (112x112) to the BGR-normalised tensor
    AdaFace expects."""
    np_img = np.array(pil_rgb_image)
    bgr_img = ((np_img[:, :, ::-1] / 255.0) - 0.5) / 0.5
    tensor = torch.tensor(bgr_img.transpose(2, 0, 1)).float().unsqueeze(0)
    return tensor


class EmbeddingResult(BaseModel):
    index: int
    filename: Optional[str] = None
    success: bool
    embedding: Optional[List[float]] = None
    norm: Optional[float] = None
    error: Optional[str] = None


class EmbeddingResponse(BaseModel):
    architecture: str
    dim: int
    count: int
    results: List[EmbeddingResult]


class Base64Request(BaseModel):
    images: List[str]
    return_norm: bool = True
    align_face: bool = True


def _decode_base64(data: str) -> Image.Image:
    if "," in data and data.lstrip().startswith("data:"):
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _embed_pil_images(model: torch.nn.Module,
                      device: str,
                      pil_images: List[Image.Image],
                      filenames: List[Optional[str]],
                      align_face: bool,
                      return_norm: bool) -> EmbeddingResponse:
    aligned_tensors: List[torch.Tensor] = []
    placeholders: List[Optional[EmbeddingResult]] = []

    for idx, (img, fname) in enumerate(zip(pil_images, filenames)):
        try:
            if align_face:
                aligned = align.get_aligned_face(image_path=None, rgb_pil_image=img)
                if aligned is None:
                    placeholders.append(EmbeddingResult(
                        index=idx, filename=fname, success=False,
                        error="face alignment failed (no face detected)"))
                    aligned_tensors.append(None)  # type: ignore[arg-type]
                    continue
            else:
                if img.size != (112, 112):
                    img = img.resize((112, 112), Image.BILINEAR)
                aligned = img
            tensor = to_input(aligned)
            aligned_tensors.append(tensor)
            placeholders.append(None)
        except Exception as exc:  # noqa: BLE001
            logger.exception("preprocessing failed for image %s", fname)
            placeholders.append(EmbeddingResult(
                index=idx, filename=fname, success=False,
                error=f"preprocessing failed: {exc}"))
            aligned_tensors.append(None)  # type: ignore[arg-type]

    valid = [(i, t) for i, t in enumerate(aligned_tensors) if t is not None]
    results: List[Optional[EmbeddingResult]] = list(placeholders)
    dim = 0

    if valid:
        batch = torch.cat([t for _, t in valid], dim=0).to(device)
        with torch.no_grad():
            features, norms = model(batch)
        features = features.detach().cpu()
        norms = norms.detach().cpu().view(-1)
        dim = features.shape[1]
        for (slot, _), feat, n in zip(valid, features, norms):
            results[slot] = EmbeddingResult(
                index=slot,
                filename=filenames[slot],
                success=True,
                embedding=feat.tolist(),
                norm=float(n) if return_norm else None,
            )

    final = [r for r in results if r is not None]
    return EmbeddingResponse(
        architecture="ir_50",
        dim=dim,
        count=len(final),
        results=final,
    )


def create_app(architecture: str = "ir_50",
               checkpoint_path: Optional[str] = None,
               device: str = "cuda:0") -> FastAPI:
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, falling back to CPU")
        device = "cpu"

    logger.info("loading AdaFace model %s on %s", architecture, device)
    model = load_pretrained_model(architecture, checkpoint_path, device)
    logger.info("model ready")

    app = FastAPI(title="AdaFace Embedding Server", version="1.0")
    app.state.model = model
    app.state.device = device
    app.state.architecture = architecture

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "architecture": app.state.architecture,
            "device": app.state.device,
            "cuda": torch.cuda.is_available(),
        }

    @app.post("/embed", response_model=EmbeddingResponse)
    async def embed(files: List[UploadFile] = File(...),
                    align_face: bool = True,
                    return_norm: bool = True) -> EmbeddingResponse:
        if not files:
            raise HTTPException(status_code=400, detail="no files uploaded")
        pil_images: List[Image.Image] = []
        filenames: List[Optional[str]] = []
        for f in files:
            try:
                content = await f.read()
                img = Image.open(io.BytesIO(content)).convert("RGB")
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400,
                                    detail=f"cannot decode {f.filename}: {exc}")
            pil_images.append(img)
            filenames.append(f.filename)
        return _embed_pil_images(app.state.model, app.state.device,
                                 pil_images, filenames,
                                 align_face=align_face, return_norm=return_norm)

    @app.post("/embed_base64", response_model=EmbeddingResponse)
    def embed_base64(payload: Base64Request) -> EmbeddingResponse:
        if not payload.images:
            raise HTTPException(status_code=400, detail="no images supplied")
        pil_images: List[Image.Image] = []
        filenames: List[Optional[str]] = []
        for i, b64 in enumerate(payload.images):
            try:
                pil_images.append(_decode_base64(b64))
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400,
                                    detail=f"cannot decode image #{i}: {exc}")
            filenames.append(f"image_{i}")
        return _embed_pil_images(app.state.model, app.state.device,
                                 pil_images, filenames,
                                 align_face=payload.align_face,
                                 return_norm=payload.return_norm)

    return app


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AdaFace embedding HTTP server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--architecture", default="ir_50",
                   choices=list(ADAFACE_MODELS.keys()))
    p.add_argument("--checkpoint", default=None,
                   help="override the default checkpoint path")
    p.add_argument("--device", default="cuda:0",
                   help="torch device, e.g. cuda:0 or cpu")
    p.add_argument("--log-level", default="info")
    return p.parse_args()


def main() -> None:
    import uvicorn

    args = _parse_args()
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    app = create_app(args.architecture, args.checkpoint, args.device)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
