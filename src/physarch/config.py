"""Domain configuration schemas with explicit SI physical units."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ThermalPhysicsConfig(BaseModel):
    """Building envelope, ventilation, and thermal RC-network parameters (SI units)."""

    ceiling_height_m: float = Field(default=3.0, gt=1.8, le=6.0)
    u_wall_ext: float = Field(default=0.28, gt=0.05, description="Exterior wall U-value [W/(m^2*K)]")
    u_wall_int: float = Field(default=1.60, gt=0.1, description="Interior partition U-value [W/(m^2*K)]")
    u_window: float = Field(default=1.40, gt=0.2, description="Glazing U-value [W/(m^2*K)]")
    shgc: float = Field(default=0.45, ge=0.05, le=0.95, description="Solar Heat Gain Coefficient [-]")
    visible_transmittance: float = Field(default=0.68, ge=0.1, le=0.95)
    default_wwr: float = Field(default=0.30, ge=0.0, le=0.90, description="Default Window-to-Wall Ratio")
    thermal_mass_per_m2: float = Field(
        default=1.65e5,
        gt=1e4,
        description="Effective zone thermal capacitance per floor area [J/(m^2*K)]",
    )
    infiltration_ach: float = Field(default=0.35, ge=0.0, description="Air changes per hour [1/h]")
    hvac_setpoint_heat_c: float = Field(default=20.5, description="Heating comfort lower bound [C]")
    hvac_setpoint_cool_c: float = Field(default=25.0, description="Cooling comfort upper bound [C]")
    internal_gain_w_m2: float = Field(default=5.0, ge=0.0, description="Occupancy/equipment gain [W/m^2]")
    cop_heating: float = Field(default=3.2, gt=0.5)
    cop_cooling: float = Field(default=3.5, gt=0.5)
    daylight_target_lux: float = Field(default=300.0, gt=50.0)


class UrbanContextConfig(BaseModel):
    """Macro-scale urban morphology and microclimate boundary parameters."""

    latitude_deg: float = Field(default=47.37, ge=-66.0, le=66.0, description="Site latitude [deg]")
    num_azimuth_sectors: int = Field(default=36, ge=8, le=180)
    ambient_temp_mean_c: float = Field(default=24.0, description="Diurnal mean outdoor dry-bulb [C]")
    ambient_temp_amp_c: float = Field(default=6.5, ge=0.0, description="Diurnal outdoor swing [C]")
    uhi_delta_c: float = Field(default=2.2, ge=0.0, le=10.0, description="Urban Heat Island offset [C]")
    peak_direct_irradiance_w_m2: float = Field(default=820.0, ge=0.0)
    peak_diffuse_irradiance_w_m2: float = Field(default=160.0, ge=0.0)
    wind_speed_m_s: float = Field(default=3.2, ge=0.0)
    wind_direction_deg: float = Field(default=240.0, ge=0.0, lt=360.0)


class CodeComplianceConfig(BaseModel):
    """Architectural code and topological reachability requirements."""

    site_half_extent_m: float = Field(default=12.0, gt=2.0)
    min_habitable_area_m2: float = Field(default=8.0, gt=1.0)
    min_service_area_m2: float = Field(default=3.0, gt=0.5)
    min_clear_width_m: float = Field(default=1.1, gt=0.4)
    max_aspect_ratio: float = Field(default=3.5, gt=1.0)
    min_egress_fiedler_value: float = Field(
        default=0.08,
        gt=0.0,
        description="Minimum algebraic connectivity lambda_2(L_egress) for spatial reachability",
    )
    min_exterior_exposure_m: float = Field(
        default=1.2,
        ge=0.0,
        description="Minimum exterior wall length for daylight-requiring habitable rooms [m]",
    )


class FlowModelConfig(BaseModel):
    """Cross-Scale Vector-Graph Rectified Flow Transformer hyperparameters."""

    max_rooms: int = Field(default=12, ge=2, le=32)
    vertices_per_room: int = Field(default=8, ge=4, le=24)
    num_room_types: int = Field(default=7, ge=2)
    hidden_dim: int = Field(default=256, ge=64)
    num_layers: int = Field(default=6, ge=2)
    num_heads: int = Field(default=8, ge=2)
    dropout: float = Field(default=0.1, ge=0.0, lt=0.5)
    ode_steps_train_unroll: int = Field(default=2, ge=1, le=16)
    ode_steps_inference: int = Field(default=32, ge=4, le=128)
    projection_steps_inference: int = Field(default=25, ge=0, le=80)


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    seed: int = Field(default=42)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    max_epochs: int = Field(default=100, ge=1)
    physics_weight: float = Field(default=3.5, ge=0.0)
    code_weight: float = Field(default=1.5, ge=0.0)
    use_config_projection: bool = Field(
        default=True,
        description="Use ConFIG orthogonal conflict-free gradient merging across FM, physics, and code losses",
    )
    physics: ThermalPhysicsConfig = Field(default_factory=ThermalPhysicsConfig)
    urban: UrbanContextConfig = Field(default_factory=UrbanContextConfig)
    code: CodeComplianceConfig = Field(default_factory=CodeComplianceConfig)
    model: FlowModelConfig = Field(default_factory=FlowModelConfig)
