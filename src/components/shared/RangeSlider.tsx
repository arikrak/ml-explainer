import { useId } from 'react';
import type { CSSProperties } from 'react';

interface RangeSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  displayValue?: string;
  disabled?: boolean;
  onChange: (value: number) => void;
}

export function RangeSlider({
  label,
  value,
  min,
  max,
  step,
  displayValue,
  disabled = false,
  onChange,
}: RangeSliderProps) {
  const id = useId();
  const formatted = displayValue ?? value.toFixed(2);
  const style = {
    '--attr-min': String(min),
    '--attr-max': String(max),
    '--control-value': String(value),
  } as CSSProperties;

  return (
    <div className="control-group">
      <div className="control-header">
        <label htmlFor={id}>{label}</label>
        <span className="control-val">{formatted}</span>
      </div>
      <input
        id={id}
        type="range"
        className="ml-slider"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        aria-valuetext={formatted}
        style={style}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
    </div>
  );
}
