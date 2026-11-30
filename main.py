# 1D VES main API/MCP file

import time
from collections import defaultdict, deque
from threading import BoundedSemaphore, Lock
from typing import Annotated, Literal
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, AliasChoices, ConfigDict, model_validator

from engine import normalize_survey_inputs, ves_inverter, normalize_forward_inputs, ves_forward

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.responses import JSONResponse

mcp = MCPServer("IndieML VES Inversion")

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield

app = FastAPI(
    title="IndieML VES Inversion API",
    version="1.0.0",
    description="1D Vertical Electrical Sounding (VES) Occam inversion API.",
    root_path="/ves/api",
    lifespan=lifespan
)

# Keep allow_origins=["*"] so external researchers/NGOs can call the open REST API from browser tools
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# --- Rate Limiting & Solver Concurrency Guards ---
RATE_LIMIT_MAX = 30          # max inversions per window per IP
RATE_LIMIT_WINDOW = 60       # sliding window in seconds
MAX_CONCURRENT_SOLVES = 4    # max simultaneous C++ pyGIMLi inversions

_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_rate_lock = Lock()
_solve_semaphore = BoundedSemaphore(MAX_CONCURRENT_SOLVES)

def check_ip_rate_limit(request: Request) -> dict[str, int]:
    # Apache ProxyPass populates X-Forwarded-For with the original client IP first
    forwarded = request.headers.get("x-forwarded-for")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (request.client.host if request.client else "unknown")
    )

    now = time.time()
    cutoff = now - RATE_LIMIT_WINDOW

    with _rate_lock:
        # Opportunistic cleanup so long-running processes don't retain stale IP keys
        if len(_rate_buckets) > 5000:
            stale_ips = [ip for ip, q in _rate_buckets.items() if not q or q[-1] < cutoff]
            for ip in stale_ips:
                del _rate_buckets[ip]

        bucket = _rate_buckets[client_ip]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()

        if len(bucket) >= RATE_LIMIT_MAX:
            reset_ts = int(bucket[0] + RATE_LIMIT_WINDOW)
            retry_after = max(1, reset_ts - int(now))
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({RATE_LIMIT_MAX} inversions per {RATE_LIMIT_WINDOW}s). Retry in {retry_after}s.",
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(RATE_LIMIT_MAX),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_ts),
                },
            )

        bucket.append(now)
        remaining = max(0, RATE_LIMIT_MAX - len(bucket))
        reset_ts = int(bucket[0] + RATE_LIMIT_WINDOW)

    return {
        "limit": RATE_LIMIT_MAX,
        "remaining": remaining,
        "reset": reset_ts,
    }


# Physical upper/lower sanity bounds to prevent C++ solver hangs or overflow
PositiveCoord = Annotated[float, Field(gt=0, le=1e6)]
PositiveRhoa = Annotated[float, Field(gt=0, le=1e7)]
BoundedSignal = Annotated[float, Field(ge=-1e7, le=1e7)]
BoundedSdPct = Annotated[float, Field(ge=0, le=100)]


class VESRequest(BaseModel):
    array_type: Literal["schlumberger", "wenner"] = "schlumberger"
    spacing: list[PositiveCoord] = Field(
        ...,
        min_length=4,
        max_length=150,
        validation_alias=AliasChoices("spacing", "ab2", "a"),
        description="4 to 150 positive spacings: AB/2 for Schlumberger, or 'a' spacing for Wenner (consistent length units, e.g. m or ft)",
    )
    mn2: list[PositiveCoord] | None = Field(
        default=None,
        min_length=4,
        max_length=150,
        validation_alias=AliasChoices("mn2", "mn_2"),
        description="Potential electrode half-spacing MN/2 (required for Schlumberger, must be > 0 and < AB/2; omitted for Wenner)",
    )
    rhoa: list[PositiveRhoa] = Field(
        ...,
        min_length=4,
        max_length=150,
        description="4 to 150 positive apparent resistivity readings matching spacing length (consistent units, e.g. Ohm-m or Ohm-ft)",
    )
    v_mV: list[BoundedSignal] | None = Field(
        default=None,
        min_length=4,
        max_length=150,
        description="Optional measured potential voltage in mV (used for QC weighting when sd_pct is omitted; flags < 10 mV)",
    )
    i_mA: list[BoundedSignal] | None = Field(
        default=None,
        min_length=4,
        max_length=150,
        description="Optional injected current in mA (used for QC weighting when sd_pct is omitted; flags < 300 mA)",
    )
    sd_pct: list[BoundedSdPct] | None = Field(
        default=None,
        min_length=4,
        max_length=150,
        description="Optional per-reading stacking standard deviation (%), clamped to a 2.0% minimum error floor to prevent singular weights",
    )
    error_pct: float = Field(
        default=3.0,
        ge=0.1,
        le=50.0,
        description="Fallback relative data error (%) applied uniformly when sd_pct is omitted",
    )
    lam: float = Field(
        default=20.0,
        ge=0.1,
        le=1000.0,
        description="Occam regularization smoothing weight (lambda), used when auto_lam is false",
    )
    auto_lam: bool = Field(
        default=False,
        description="Select the smoothest candidate from [500, 200, 100, 50, 20, 10, 5] reaching chi2 <= 1.05 via discrepancy principle (overrides lam; if no candidate reaches the target, falls back to the smoothest candidate within 10% of the lowest achieved chi2)",
    )
    include_envelope: bool = Field(
        default=False,
        description="Compute min/max regularization sensitivity bounds by bracketing the selected lambda at 0.3x and 3.0x",
    )
    max_iter: int = Field(
        default=20,
        ge=1,
        le=50,
        description="Maximum Occam inversion iterations",
    )

    model_config = ConfigDict(
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "array_type": "schlumberger",
                    "ab2": [1.5, 2.5, 4.0, 6.0, 10.0, 15.0, 25.0, 40.0, 60.0, 100.0],
                    "mn2": [0.5, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0, 10.0],
                    "rhoa": [45.2, 42.8, 38.1, 31.5, 24.0, 19.8, 18.2, 22.5, 29.4, 38.0],
                },
                {
                    "array_type": "wenner",
                    "a": [1, 2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40],
                    "rhoa": [4.2, 5.4, 4.85, 4.5, 4.03, 3.76, 3.78, 3.47, 3.09, 2.96, 2.85, 2.59],
                    "sd_pct": [0.5, 0.5, 0.5, 0.5, 0.5, 0.8, 0.8, 1.0, 1.0, 1.2, 1.2, 1.5],
                    "lam": 20.0,
                },
            ]
        },
    )

    @model_validator(mode="before")
    @classmethod
    def check_array_spacing_alias(cls, data: dict) -> dict:
        if not isinstance(data, dict):
            return data

        array_clean = str(data.get("array_type", "schlumberger")).lower().strip()

        # Prevent passing multiple spacing aliases simultaneously
        provided_keys = [k for k in ("spacing", "ab2", "a") if k in data and data[k] is not None]
        if len(provided_keys) > 1:
            raise ValueError(
                f"Provide only one spacing field, not multiple: {', '.join(provided_keys)}."
            )

        if array_clean == "wenner" and "ab2" in data and data["ab2"] is not None:
            raise ValueError(
                "Do not pass 'ab2' for Wenner arrays. Use 'a' or 'spacing' (inter-electrode spacing a), "
                "as Wenner automatically converts AB/2 = 1.5 * a."
            )

        if array_clean == "schlumberger" and "a" in data and data["a"] is not None:
            raise ValueError(
                "Do not pass 'a' for Schlumberger arrays. Use 'ab2' or 'spacing' (current electrode half-spacing AB/2)."
            )

        return data



class VESResponse(BaseModel):
    ab2: list[float]
    mn2: list[float]
    rhoa_obs: list[float]
    rhoa_calc: list[float]
    depths: list[float]
    resistivity: list[float]
    resistivity_min: list[float] | None = None
    resistivity_max: list[float] | None = None
    step_depths: list[float]
    step_resistivity: list[float]
    step_resistivity_min: list[float] | None = None
    step_resistivity_max: list[float] | None = None
    doi_depth: float
    lam_used: float
    rms_error_pct: float
    chi2: float
    qc_flags: list[str]


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/invert", response_model=VESResponse)
def run_inversion(
    payload: VESRequest,
    response: Response,
    rate_data: dict = Depends(check_ip_rate_limit),
):
    try:
        normalized = normalize_survey_inputs(
            spacing=payload.spacing,
            rhoa=payload.rhoa,
            array_type=payload.array_type,
            mn2=payload.mn2,
            v_mV=payload.v_mV,
            i_mA=payload.i_mA,
            sd_pct=payload.sd_pct,
            error_pct=payload.error_pct,
            lam=payload.lam,
            auto_lam=payload.auto_lam,
            include_envelope=payload.include_envelope,
            max_iter=payload.max_iter,
        )
        with _solve_semaphore:
            result = ves_inverter(**normalized)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Inversion solver encountered an internal error.") from exc

    # Inject Rate Limit Headers (matching IndieML Substance API convention)
    response.headers["X-RateLimit-Limit"] = str(rate_data["limit"])
    response.headers["X-RateLimit-Remaining"] = str(rate_data["remaining"])
    response.headers["X-RateLimit-Reset"] = str(rate_data["reset"])

    return result



# --- FORWARD VES ENDPOINT ---
class VESForwardRequest(BaseModel):
    array_type: Literal["schlumberger", "wenner"] = "schlumberger"
    spacing: list[PositiveCoord] = Field(
        ...,
        min_length=4,
        max_length=150,
        validation_alias=AliasChoices("spacing", "ab2", "a"),
        description="4 to 150 positive spacings: AB/2 for Schlumberger, or 'a' spacing for Wenner (consistent length units, e.g. m or ft)",
    )
    mn2: list[PositiveCoord] | None = Field(
        default=None,
        min_length=4,
        max_length=150,
        validation_alias=AliasChoices("mn2", "mn_2"),
        description="Potential electrode half-spacing MN/2 (required for Schlumberger, must be > 0 and < AB/2; omitted for Wenner)",
    )
    thicknesses: list[PositiveCoord] = Field(
        ...,
        min_length=1,
        max_length=49,
        description="Thicknesses of the top N-1 finite layers (same length units as spacing; bottom layer is a semi-infinite half-space)",
    )
    resistivities: list[PositiveRhoa] = Field(
        ...,
        min_length=2,
        max_length=50,
        description="True layer resistivities from surface layer down to bottom half-space (length must equal len(thicknesses) + 1)",
    )
    noise_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=25.0,
        description="Optional relative Gaussian noise (%) to generate synthetic noisy field readings in rhoa_noisy",
    )
    seed: int | None = Field(
        default=None,
        description="Optional integer RNG seed for reproducible synthetic noise",
    )

    model_config = ConfigDict(
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "array_type": "schlumberger",
                    "ab2": [1.5, 2.5, 4.0, 6.0, 10.0, 15.0, 25.0, 40.0, 60.0, 100.0],
                    "mn2": [0.5, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0, 10.0],
                    "thicknesses": [4.0, 14.0],
                    "resistivities": [80.0, 15.0, 250.0],
                    "noise_pct": 3.0,
                    "seed": 42,
                }
            ]
        },
    )
    
    @model_validator(mode="before")
    @classmethod
    def check_array_spacing_alias(cls, data: dict) -> dict:
        if not isinstance(data, dict):
            return data

        array_clean = str(data.get("array_type", "schlumberger")).lower().strip()

        # Prevent passing multiple spacing aliases simultaneously
        provided_keys = [k for k in ("spacing", "ab2", "a") if k in data and data[k] is not None]
        if len(provided_keys) > 1:
            raise ValueError(
                f"Provide only one spacing field, not multiple: {', '.join(provided_keys)}."
            )

        if array_clean == "wenner" and "ab2" in data and data["ab2"] is not None:
            raise ValueError(
                "Do not pass 'ab2' for Wenner arrays. Use 'a' or 'spacing' (inter-electrode spacing a), "
                "as Wenner automatically converts AB/2 = 1.5 * a."
            )

        if array_clean == "schlumberger" and "a" in data and data["a"] is not None:
            raise ValueError(
                "Do not pass 'a' for Schlumberger arrays. Use 'ab2' or 'spacing' (current electrode half-spacing AB/2)."
            )

        return data


class VESForwardResponse(BaseModel):
    ab2: list[float]
    mn2: list[float]
    rhoa_true: list[float]
    rhoa_noisy: list[float] | None = None
    layer_depths: list[float]
    doi_depth: float


@app.post("/forward", response_model=VESForwardResponse)
def run_forward(
    payload: VESForwardRequest,
    response: Response,
    rate_data: dict = Depends(check_ip_rate_limit),
):
    try:
        normalized = normalize_forward_inputs(
            spacing=payload.spacing,
            thicknesses=payload.thicknesses,
            resistivities=payload.resistivities,
            array_type=payload.array_type,
            mn2=payload.mn2,
            noise_pct=payload.noise_pct,
            seed=payload.seed,
        )
        with _solve_semaphore:
            result = ves_forward(**normalized)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Forward solver encountered an internal error.") from exc

    response.headers["X-RateLimit-Limit"] = str(rate_data["limit"])
    response.headers["X-RateLimit-Remaining"] = str(rate_data["remaining"])
    response.headers["X-RateLimit-Reset"] = str(rate_data["reset"])

    return result




# --- MCP ENDPOINT ---

SD_PCT_FLOOR = 2.0

BASE_DISCLAIMER = (
    "Occam inversion returns one smooth model out of many that fit the data about equally "
    "well (non-uniqueness), so layer boundaries, thicknesses and resistivity values are "
    "estimates rather than measurements. Smooth Occam regularization damps thin or "
    "low-contrast zones: layers thinner than roughly half their depth or with less than "
    "2x resistivity contrast are typically underestimated or smoothed out. Resistivity "
    "alone does not identify lithology or water quality; confirm with local geology, "
    "well logs or other data. Use as screening support, not as the sole basis for "
    "drilling, construction or other high-stakes decisions."
)


def build_interpretation_notes(
    result: dict,
    *,
    n_points: int,
    auto_lam: bool,
    include_envelope: bool,
    sd_pct: list[float] | None,
) -> list[str]:
    """Plain-language caveats driven by the actual inversion result."""
    notes = [BASE_DISCLAIMER]

    doi = result.get("doi_depth")
    if doi is not None:
        notes.append(
            f"Depth of investigation is about {doi:g} (input length units). Model values "
            "near or below this depth are weakly constrained by the data."
        )

    chi2 = result.get("chi2")
    if chi2 is not None:
        if chi2 < 0.5:
            if auto_lam and result.get("lam_used", 0) >= 500.0:
                notes.append(
                    f"chi2 = {chi2:g} is below 0.5 because auto_lam reached its upper smoothing "
                    "ceiling (500); the data is smooth enough that even maximum regularization fits tightly."
                )
            else:
                notes.append(
                    f"chi2 = {chi2:g} is well below 1: the fit is tighter than the assumed data "
                    "error, so the error level is probably higher than the real noise. Consider "
                    "lowering error_pct or supplying measured sd_pct."
                )
        elif chi2 > 1.5:
            notes.append(
                f"chi2 = {chi2:g} is well above 1: the model does not fit within the assumed "
                "error. Possible causes are underestimated noise, outlier readings, lateral "
                "variation (non-1D structure) or too much smoothing"
                + ("." if auto_lam else " (try auto_lam=True).")
            )
        if auto_lam and chi2 > 1.05:
            notes.append(
                "No candidate lambda reached the chi2 <= 1.05 target, so auto_lam fell back "
                "to the smoothest candidate within 10% of the best achieved fit."
            )

    if n_points < 8:
        notes.append(
            f"Only {n_points} readings were supplied, so vertical resolution is limited. "
            "Treat fine structure in the profile as unconstrained."
        )

    if sd_pct and any(v < SD_PCT_FLOOR for v in sd_pct):
        notes.append(
            f"sd_pct values below {SD_PCT_FLOOR:g}% were raised to the {SD_PCT_FLOOR:g}% "
            "error floor, so the reported RMS and chi2 reflect that floor."
        )

    if include_envelope:
        notes.append(
            "The min/max envelope shows sensitivity to smoothing only (0.3x to 3x lambda). "
            "It does not include data noise or the full range of equivalent models, so true "
            "uncertainty is larger than the ribbon suggests."
        )
    else:
        notes.append(
            "No sensitivity envelope was requested. Set include_envelope=True to see how "
            "much the profile changes with the smoothing weight."
        )

    if result.get("qc_flags"):
        notes.append(
            "QC flags were raised (see qc_flags). Note that a single large residual outlier "
            "can pull the smooth model and trigger smaller knock-on flags on neighboring stations."
        )

    return notes


@mcp.tool()
def invert_ves_sounding(
    spacing: Annotated[
        list[float],
        Field(description="4 to 150 positive spacings: AB/2 for Schlumberger, or 'a' spacing for Wenner (consistent length units, e.g. m or ft)"),
    ],
    rhoa: Annotated[
        list[float],
        Field(description="4 to 150 positive apparent resistivity readings matching spacing length (consistent units, e.g. Ohm-m or Ohm-ft)"),
    ],
    array_type: Annotated[
        Literal["schlumberger", "wenner"],
        Field(description="Electrode configuration: 'schlumberger' or 'wenner'"),
    ] = "schlumberger",
    mn2: Annotated[
        list[float] | None,
        Field(description="Potential electrode half-spacing MN/2 (required for Schlumberger, must be > 0 and < AB/2; omitted for Wenner)"),
    ] = None,
    v_mV: Annotated[
        list[float] | None,
        Field(description="Optional measured potential voltage in mV (used for QC weighting when sd_pct is omitted; flags < 10 mV)"),
    ] = None,
    i_mA: Annotated[
        list[float] | None,
        Field(description="Optional injected current in mA (used for QC weighting when sd_pct is omitted; flags < 300 mA)"),
    ] = None,
    sd_pct: Annotated[
        list[float] | None,
        Field(description="Optional per-reading stacking standard deviation (%), clamped to a 2.0% minimum error floor to prevent singular weights"),
    ] = None,
    error_pct: Annotated[
        float,
        Field(description="Fallback relative data error (%) applied uniformly when sd_pct is omitted"),
    ] = 3.0,
    lam: Annotated[
        float,
        Field(description="Occam regularization smoothing weight (lambda), used when auto_lam is false"),
    ] = 20.0,
    auto_lam: Annotated[
        bool,
        Field(description="Select the smoothest candidate from [500, 200, 100, 50, 20, 10, 5] reaching chi2 <= 1.05 via discrepancy principle (overrides lam; if no candidate reaches the target, falls back to the smoothest candidate within 10% of the lowest achieved chi2)"),
    ] = False,
    include_envelope: Annotated[
        bool,
        Field(description="Compute min/max regularization sensitivity bounds by bracketing the selected lambda at 0.3x and 3.0x"),
    ] = False,
    max_iter: Annotated[
        int,
        Field(description="Maximum Occam inversion iterations"),
    ] = 20,
) -> dict:
    """Invert 1D Vertical Electrical Sounding (VES) apparent resistivity field data into a 
    layered subsurface resistivity depth profile using pyGIMLi Occam inversion. Pass consistent 
    length and resistivity units (e.g., m and Ohm-m, or ft and Ohm-ft).

    The result is a smooth, non-unique model, not a unique layered earth. When explaining
    results to a user, always report doi_depth, chi2, rms_error_pct, qc_flags, and the
    interpretation_notes field; describe features near or below doi_depth as weakly
    constrained; and treat the min/max envelope as sensitivity to smoothing only, not full
    uncertainty.

    Decision & Interpretation Rules:
    - If NO local geology/hydrogeology context is provided: do not guess lithology or issue a
      blind drilling recommendation from resistivity alone—ask for the site's geological
      setting and present results as screening support.
    - If local geological context IS provided AND the fit is physically consistent (chi2 <= 1.5,
      few/no residual outliers, target above doi_depth): translate resistivity zones into
      plausible site-specific lithologies, note that smooth Occam transitions sit ~15-25%
      deeper than sharp block boundaries, and provide a candidate screening/target depth
      interval (with standard borehole verification caveats).
    - If data fit is poor (chi2 > 1.5 or major high-spacing residuals): advise against drilling
      on this sounding alone and explain the specific field or 2D/lateral causes."""
    if len(spacing) > 150 or len(rhoa) > 150:
        raise ToolError("Maximum 150 sounding points allowed per inversion.")
    try:
        normalized = normalize_survey_inputs(
            spacing=spacing,
            rhoa=rhoa,
            array_type=array_type,
            mn2=mn2,
            v_mV=v_mV,
            i_mA=i_mA,
            sd_pct=sd_pct,
            error_pct=error_pct,
            lam=lam,
            auto_lam=auto_lam,
            include_envelope=include_envelope,
            max_iter=max_iter,
        )
        with _solve_semaphore:
            result = ves_inverter(**normalized)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc

    result["interpretation_notes"] = build_interpretation_notes(
        result,
        n_points=len(spacing),
        auto_lam=auto_lam,
        include_envelope=include_envelope,
        sd_pct=sd_pct,
    )
    return result


@mcp.tool()
def forward_ves_sounding(
    spacing: Annotated[
        list[float],
        Field(description="4 to 150 positive spacings: AB/2 for Schlumberger, or 'a' spacing for Wenner (consistent length units, e.g. m or ft)"),
    ],
    thicknesses: Annotated[
        list[float],
        Field(description="Thicknesses of the top N-1 finite layers (same length units as spacing; bottom layer is a semi-infinite half-space)"),
    ],
    resistivities: Annotated[
        list[float],
        Field(description="True layer resistivities from surface layer down to bottom half-space (length must equal len(thicknesses) + 1)"),
    ],
    array_type: Annotated[
        Literal["schlumberger", "wenner"],
        Field(description="Electrode configuration: 'schlumberger' or 'wenner'"),
    ] = "schlumberger",
    mn2: Annotated[
        list[float] | None,
        Field(description="Potential electrode half-spacing MN/2 (required for Schlumberger, must be > 0 and < AB/2; omitted for Wenner)"),
    ] = None,
    noise_pct: Annotated[
        float,
        Field(
            ge=0.0,
            le=25.0,
            description="Relative Gaussian noise percentage (0.0 to 25.0%) to populate rhoa_noisy (0.0 returns noise-free rhoa_true only). For closed-loop inversion tests, pass uniform [noise_pct]*N as sd_pct (noting invert_ves_sounding enforces a 2.0% minimum error floor)",
        ),
    ] = 0.0,
    seed: Annotated[
        int | None,
        Field(description="Optional integer RNG seed for reproducible synthetic noise"),
    ] = None,
) -> dict:
    """Simulate a synthetic 1D Vertical Electrical Sounding (VES) apparent resistivity curve from known subsurface layer thicknesses and resistivities. Returns rhoa_true, optional rhoa_noisy (when noise_pct > 0), cumulative interface depths (layer_depths), and doi_depth. Useful for pre-survey electrode spread design and inversion benchmarking."""
    if len(spacing) > 150:
        raise ToolError("Maximum 150 sounding spacings allowed per forward simulation.")
    if len(resistivities) > 50 or len(thicknesses) > 49:
        raise ToolError("Maximum 50 subsurface layers allowed per forward simulation.")
    try:
        normalized = normalize_forward_inputs(
            spacing=spacing,
            thicknesses=thicknesses,
            resistivities=resistivities,
            array_type=array_type,
            mn2=mn2,
            noise_pct=noise_pct,
            seed=seed,
        )
        with _solve_semaphore:
            return ves_forward(**normalized)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc

mcp_app = mcp.streamable_http_app(streamable_http_path="/", stateless_http=True)



async def mcp_rate_limit_wrapper(scope, receive, send):
    if scope["type"] == "http":
        if not scope.get("path"):
            scope = dict(scope, path="/")

        if scope.get("method") == "POST":
            request = Request(scope, receive)
            try:
                check_ip_rate_limit(request)
            except HTTPException as exc:
                response = JSONResponse(
                    content={"detail": exc.detail},
                    status_code=exc.status_code,
                    headers=exc.headers or {},
                )
                await response(scope, receive, send)
                return

    await mcp_app(scope, receive, send)


app.mount("/mcp", mcp_rate_limit_wrapper)
