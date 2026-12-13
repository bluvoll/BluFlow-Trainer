import { useEffect, useRef, useState } from 'react';
import { useStore } from './store';
import type { LRSchedulePoint, LRSchedulePreviewData, LRScheduleSegment } from './types';

const LEFT = 56,
  RIGHT = 14,
  TOP = 28,
  BOTTOM = 34;

function formatLR(value: number, digits = 3): string {
  if (!Number.isFinite(value) || value === 0) return '0';
  const abs = Math.abs(value);
  if (abs < 1e-2 || abs >= 1e4) {
    const [mantissa, exp] = value.toExponential(Math.max(0, digits - 1)).split('e');
    const cleanMantissa = mantissa.replace(/\.?0+$/, '');
    const cleanExp = exp.replace(/^\+/, '').replace(/^(-?)0+(\d)/, '$1$2');
    return `${cleanMantissa}e${cleanExp}`;
  }
  return String(Number(value.toPrecision(digits)));
}

function formatAxis(value: number, axis: 'steps' | 'epochs'): string {
  if (axis === 'steps') return String(Math.round(value));
  if (Math.abs(value - Math.round(value)) < 1e-4) return String(Math.round(value));
  return String(Number(value.toPrecision(3)));
}

function formatMul(value: number): string {
  return `${Number(value.toPrecision(3))}×`;
}

function LRSchedulePlot({
  data,
}: {
  data: LRSchedulePreviewData & { points: LRSchedulePoint[] };
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const points = data.points;
  const last = Math.max(0, points.length - 1);
  const [index, setIndex] = useState(0);
  const clampedIndex = Math.min(index, last);
  const active = points[clampedIndex] ?? points[0];
  const axis = data.axis ?? 'steps';
  const total = data.total ?? active.x;
  const segments: LRScheduleSegment[] = data.segments ?? [];
  const baseLr = data.baseLr ?? 0;
  const useMultiplierAxis = baseLr <= 0;
  const activeSegment = segments.length > 1 ? segments[active.segment] : undefined;

  const positionLabel =
    axis === 'steps'
      ? `Step ${active.step ?? Math.round(active.x)}/${total}`
      : `Epoch ${formatAxis(active.x, 'epochs')}/${formatAxis(total, 'epochs')}`;
  const valueLabel = useMultiplierAxis
    ? formatMul(active.mul)
    : `${formatLR(active.lr, 3)} (${formatMul(active.mul)})`;
  const readout = activeSegment
    ? `${positionLabel} · ${activeSegment.label} · ${valueLabel}`
    : `${positionLabel} · ${valueLabel}`;

  useEffect(() => {
    const element = canvas.current!;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ width, height });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const { width, height } = size;
    const plotWidth = width - LEFT - RIGHT;
    const plotHeight = height - TOP - BOTTOM;
    if (plotWidth <= 0 || plotHeight <= 0 || !points.length) return;

    const element = canvas.current!;
    const ratio = window.devicePixelRatio || 1;
    element.width = Math.round(width * ratio);
    element.height = Math.round(height * ratio);
    const ctx = element.getContext('2d')!;
    ctx.scale(ratio, ratio);

    const styles = getComputedStyle(element);
    const accent = styles.getPropertyValue('--ui-accent').trim() || '#b89ef0';
    const muted = styles.getPropertyValue('--ui-muted').trim() || '#98a2b8';
    const border = styles.getPropertyValue('--ui-border').trim() || '#2a3142';

    const minX = points[0].x;
    const maxX = Math.max(points[last].x, axis === 'epochs' ? total : points[last].x);
    const spanX = maxX - minX;
    const xOf = (val: number) =>
      spanX > 0 ? LEFT + ((val - minX) / spanX) * plotWidth : LEFT + plotWidth / 2;

    const metricOf = (point: LRSchedulePoint) => (useMultiplierAxis ? point.mul : point.lr);
    const maxMetric = Math.max(...points.map(metricOf), useMultiplierAxis ? 1 : baseLr);
    const ceiling = maxMetric > 0 ? maxMetric * 1.08 : 1;
    const yOf = (val: number) => TOP + (1 - val / ceiling) * plotHeight;

    ctx.clearRect(0, 0, width, height);
    ctx.font = '10px "Segoe UI", sans-serif';

    // Stage / curriculum background bands and boundaries.
    if (segments.length > 1) {
      for (let i = 0; i < segments.length; i++) {
        const seg = segments[i];
        const leftX = xOf(seg.start);
        const rightX = xOf(seg.end);
        const bandWidth = rightX - leftX;
        if (i % 2 === 1 && bandWidth > 0) {
          ctx.fillStyle = 'rgba(184, 158, 240, 0.055)';
          ctx.fillRect(leftX, TOP, bandWidth, plotHeight);
        }
        if (i > 0) {
          ctx.save();
          ctx.strokeStyle = '#364059';
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(leftX, TOP);
          ctx.lineTo(leftX, TOP + plotHeight);
          ctx.stroke();
          ctx.restore();
        }
        if (bandWidth >= 30) {
          ctx.fillStyle = muted;
          ctx.textAlign = 'center';
          ctx.fillText(seg.label, leftX + bandWidth / 2, TOP - 5);
        }
      }
    }

    // Y-axis header and horizontal gridlines.
    ctx.fillStyle = muted;
    ctx.textAlign = 'left';
    ctx.fillText(useMultiplierAxis ? 'LR multiplier (×)' : 'Learning rate', 4, 11);

    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
      const value = ceiling * frac;
      const gy = yOf(value);
      ctx.beginPath();
      ctx.moveTo(LEFT, gy);
      ctx.lineTo(LEFT + plotWidth, gy);
      ctx.stroke();
      ctx.fillStyle = muted;
      ctx.fillText(
        useMultiplierAxis ? `${Number(value.toPrecision(2))}×` : formatLR(value, 2),
        LEFT - 6,
        gy + 3.5,
      );
    }

    // Reference 1x base LR line when stages boost LR above base LR.
    if (!useMultiplierAxis && baseLr > 0 && maxMetric > baseLr * 1.005) {
      const baseY = yOf(baseLr);
      ctx.save();
      ctx.strokeStyle = 'rgba(152, 162, 184, 0.45)';
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(LEFT, baseY);
      ctx.lineTo(LEFT + plotWidth, baseY);
      ctx.stroke();
      ctx.restore();
    }

    // X-axis ticks and caption.
    ctx.fillStyle = muted;
    ctx.textAlign = 'center';
    const ticks = spanX > 0 ? [0, 0.25, 0.5, 0.75, 1] : [0.5];
    for (const frac of ticks) {
      const val = spanX > 0 ? minX + frac * spanX : minX;
      const gx = LEFT + frac * plotWidth;
      ctx.fillText(formatAxis(val, axis), gx, height - BOTTOM + 14);
    }
    ctx.fillText(axis === 'steps' ? 'Optimizer step' : 'Epoch', LEFT + plotWidth / 2, height - 4);

    // Translucent area under the LR curve.
    if (points.length > 1) {
      const gradient = ctx.createLinearGradient(0, TOP, 0, TOP + plotHeight);
      gradient.addColorStop(0, 'rgba(184, 158, 240, 0.20)');
      gradient.addColorStop(1, 'rgba(184, 158, 240, 0.01)');
      ctx.fillStyle = gradient;
      ctx.beginPath();
      ctx.moveTo(xOf(points[0].x), TOP + plotHeight);
      for (const point of points) ctx.lineTo(xOf(point.x), yOf(metricOf(point)));
      ctx.lineTo(xOf(points[last].x), TOP + plotHeight);
      ctx.closePath();
      ctx.fill();
    }

    // Crisp LR curve stroke.
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    points.forEach((point, i) => {
      const px = xOf(point.x);
      const py = yOf(metricOf(point));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // Active scrub crosshair and marker.
    const activeX = xOf(active.x);
    const activeY = yOf(metricOf(active));
    ctx.save();
    ctx.strokeStyle = 'rgba(199, 178, 246, 0.4)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(activeX, TOP);
    ctx.lineTo(activeX, TOP + plotHeight);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(activeX, activeY, 3.5, 0, 2 * Math.PI);
    ctx.fill();
    element.dataset.rendered = 'true';
  }, [active, axis, baseLr, last, points, segments, size, total, useMultiplierAxis]);

  const select = (next: number) => setIndex(Math.max(0, Math.min(next, last)));

  const selectByPointer = (clientX: number, rect: DOMRect) => {
    const plotWidth = rect.width - LEFT - RIGHT;
    if (plotWidth <= 0 || !points.length) return;
    const minX = points[0].x;
    const maxX = Math.max(points[last].x, axis === 'epochs' ? total : points[last].x);
    const frac = Math.max(0, Math.min(1, (clientX - rect.left - LEFT) / plotWidth));
    const targetX = minX + frac * (maxX - minX);
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < points.length; i++) {
      const d = Math.abs(points[i].x - targetX);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    select(best);
  };

  return (
    <>
      <header>
        <strong>LR schedule</strong>
        <output aria-hidden="true">{readout}</output>
      </header>
      <canvas
        ref={canvas}
        role="slider"
        tabIndex={0}
        aria-label="Inspect learning rate schedule"
        aria-valuemin={0}
        aria-valuemax={last}
        aria-valuenow={clampedIndex}
        aria-valuetext={readout}
        onPointerMove={(event) =>
          selectByPointer(event.clientX, event.currentTarget.getBoundingClientRect())
        }
        onPointerDown={(event) =>
          selectByPointer(event.clientX, event.currentTarget.getBoundingClientRect())
        }
        onKeyDown={(event) => {
          const jump = Math.max(1, Math.round(last / 10));
          const next = {
            ArrowLeft: clampedIndex - 1,
            ArrowDown: clampedIndex - 1,
            ArrowRight: clampedIndex + 1,
            ArrowUp: clampedIndex + 1,
            PageDown: clampedIndex - jump,
            PageUp: clampedIndex + jump,
            Home: 0,
            End: last,
          }[event.key];
          if (typeof next !== 'number') return;
          event.preventDefault();
          select(next);
        }}
      />
      <p className="lr-schedule-summary">
        Peak {formatLR(data.peakLr ?? 0, 3)} · End {formatLR(data.endLr ?? 0, 3)}
        {data.note ? ` · ${data.note}` : ''}
      </p>
    </>
  );
}

export default function LRSchedulePreview() {
  const preview = useStore((value) => value.state?.validation.lrSchedulePreview ?? null);
  return (
    <section
      className="lr-schedule-preview"
      aria-label="Learning rate schedule preview"
      data-testid="lr-schedule-preview"
    >
      {preview?.points?.length ? (
        <LRSchedulePlot data={preview as LRSchedulePreviewData & { points: LRSchedulePoint[] }} />
      ) : (
        <>
          <header>
            <strong>LR schedule</strong>
          </header>
          <p role="status">{preview?.error || 'Updating LR schedule preview…'}</p>
        </>
      )}
    </section>
  );
}
