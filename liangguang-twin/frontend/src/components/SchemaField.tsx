import { useState } from 'react';
import type { ParamSchema } from '../types';

const parameterLabels: Record<string, string> = {
  q: '拓扑电荷 q',
  delta_deg: '延迟量 δ (°)',
  alpha0_deg: '光轴偏角 α₀ (°)',
  mode: '调制模式',
  delta_l: '方位阶增量 Δℓ',
  delta_p: '径向阶增量 Δp',
  target_l: '目标角动量 ℓ',
  superposition_weights: '复振幅权重',
  diffraction_efficiency: '衍射效率',
  transmission: '透射率',
  preserve_pol: '保持偏振',
  pass_l: '直通模式 ℓ',
  mode_map: '模式映射',
  crosstalk: '串扰',
  delay_bins: '延迟时隙数',
  delay_ps: '群延迟 (ps)',
  loss_db: '损耗 (dB)',
  pol_selective: '作用偏振',
  bin_phases_deg: '各时隙相位 (°)',
  bin_angles_deg: '各时隙偏转角 (°)',
  phase_deg: '相位 (°)',
  angle_deg: '角度 (°)',
  rf_mod_depth_rad: '射频调制深度 (rad)',
  rf_phase_deg: '射频相位 (°)',
  harmonic: '谐波阶数',
  freq_cutoff: '频率箱截断',
  spectral_phases_deg: '各频率箱相位 (°)',
  spectral_attenuation_db: '各频率箱衰减 (dB)',
  bin_spacing_ghz: '频率箱间距 (GHz)',
  pass_bin: '直通频率箱',
  squeeze_mode: '压缩模式',
  squeezing_db: '压缩量 (dB)',
  squeeze_angle_deg: '压缩角 (°)',
  displacement_re: '位移 Re(α)',
  displacement_im: '位移 Im(α)',
  thermal_n: '热光子数',
  lo_phase_deg: '本振相位 (°)',
  quantum_efficiency: '量子效率',
  electronic_noise_db: '电子噪声 (dB)',
  n_samples: '采样数',
  walkoff_axis: '走离轴',
  z_shift: '反射层位移 Δz',
  flip_oam_on_reflect: '反射翻转 ℓ',
  detector_mode: '探测模式',
  time_gate_bin: '时间门时隙',
  time_jitter_ps: '时间抖动 FWHM (ps)',
  source_kind: '光源统计',
  mu: '平均光子数 μ',
  n_max: '光子数截断',
  initial_l: '初始方位阶 ℓ',
  initial_p: '初始径向阶 p',
  oam_state: 'OAM 初态',
  oam_pump_l: '泵浦角动量 ℓ',
  oam_entangled_d: 'OAM 纠缠维数',
  initial_time_bin: '初始时间箱',
  initial_freq_bin: '初始频率箱',
  time_bin_state: '时间箱初态',
  time_bin_phase_deg: '时间箱相对相位 (°)',
  freq_bin_state: '频率箱初态',
  freq_bin_phase_deg: '频率箱相对相位 (°)',
  freq_comb_d: '频率梳维数',
  arm: '探测臂',
};

export function parameterLabel(schema: ParamSchema) {
  return /[一-龥]/.test(schema.label) ? schema.label : (parameterLabels[schema.name] ?? schema.label);
}

/** Commit scalar and structured values on blur, allowing incomplete numeric/JSON drafts. */
export function SchemaField({
  schema,
  value,
  disabled,
  commit,
}: {
  schema: ParamSchema;
  value: unknown;
  disabled: boolean;
  commit: (v: unknown) => void;
}) {
  const { name, kind } = schema;
  const original = value == null ? '' : kind === 'dict' ? JSON.stringify(value) : String(value);
  const [draft, setDraft] = useState(original);
  const [error, setError] = useState('');
  function save() {
    if (draft === original) return;
    try {
      let parsed: unknown = draft;
      if (kind === 'dict') {
        parsed = JSON.parse(draft);
        if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed))
          throw Error('请输入 JSON 对象');
      } else if (kind !== 'str') {
        parsed = draft.trim() === '' && kind === 'optional_int' ? null : Number(draft);
        if (
          parsed !== null &&
          (!draft.trim() || !Number.isFinite(parsed) || (kind.includes('int') && !Number.isInteger(parsed)))
        )
          throw Error('请检查数值格式');
      }
      setError('');
      setDraft(original);
      commit(parsed);
    } catch {
      setError(kind === 'dict' ? '请输入有效的 JSON 对象' : '请检查数值格式');
    }
  }
  return (
    <div className="param-row">
      <label className="dof-field">
        <span>{parameterLabel(schema)}</span>
        {kind === 'bool' ? (
          <input
            type="checkbox"
            checked={Boolean(value)}
            disabled={disabled}
            onChange={(e) => commit(e.target.checked)}
          />
        ) : (
          <input
            className="input"
            aria-label={name}
            value={draft}
            disabled={disabled}
            placeholder={kind === 'optional_int' ? '全部时间箱' : undefined}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={save}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur();
            }}
          />
        )}
      </label>
      {error && <small role="alert">{error}</small>}
    </div>
  );
}
