import { RISK_BANDS, bandForLevel, bandForScore, fmt, timeAgo, toScore100 } from './helpers';

/*
 * These live under src/ so `react-scripts test` (jest, jsdom) picks them up.
 * The old tests/frontend/test_app.js sat outside the CRA roots, imported
 * @testing-library/react (never a dependency) and had an empty test body — so it
 * asserted nothing and could not have run.
 */

describe('risk bands', () => {
  it('matches the backend 5-tier scale', () => {
    expect(RISK_BANDS.map((b) => b.key)).toEqual(
      ['LOW', 'MODERATE', 'HIGH', 'SEVERE', 'CRITICAL'],
    );
  });

  it.each([
    [0, 'LOW'], [0.4, 'LOW'], [0.41, 'MODERATE'], [0.6, 'MODERATE'],
    [0.61, 'HIGH'], [0.89, 'HIGH'], [0.9, 'SEVERE'], [0.95, 'SEVERE'],
    [0.96, 'CRITICAL'], [1, 'CRITICAL'],
  ])('bandForScore(%s) -> %s', (score, key) => {
    expect(bandForScore(score).key).toBe(key);
  });

  it('maps legacy level names onto the current scale', () => {
    expect(bandForLevel('MEDIUM').key).toBe('MODERATE');
    expect(bandForLevel('SAFE').key).toBe('LOW');
    expect(bandForLevel('CRITICAL').key).toBe('CRITICAL');
  });

  it('never invents LOW for a missing or unknown score', () => {
    expect(bandForLevel(null, null).key).toBe('NO_SCORE');
    expect(bandForLevel('UNKNOWN').key).toBe('NO_SCORE');
    expect(bandForLevel(null, 0.2).key).toBe('LOW');
  });
});

describe('toScore100', () => {
  it('scales probabilities', () => {
    expect(toScore100(0.42)).toBeCloseTo(42);
    expect(toScore100(1)).toBe(100);
  });

  it('returns 0 for non-numeric input instead of NaN', () => {
    expect(toScore100(undefined)).toBe(0);
    expect(toScore100(null)).toBe(0);
    expect(toScore100('abc')).toBe(0);
  });
});

describe('fmt', () => {
  it('formats finite numbers', () => {
    expect(fmt(3.14159, 2)).toBe('3.14');
    expect(fmt(0, 1)).toBe('0.0');   // zero is a value, not a missing reading
  });

  it('never throws on missing values', () => {
    // Several components called `value.toFixed(n)` directly and crashed the
    // whole page when the API omitted the field.
    expect(fmt(undefined)).toBe('—');
    expect(fmt(null)).toBe('—');
    expect(fmt(NaN)).toBe('—');
  });
});

describe('timeAgo', () => {
  it('renders a relative label from an ISO timestamp', () => {
    const twoMinAgo = new Date(Date.now() - 120000).toISOString();
    expect(timeAgo(twoMinAgo)).toBe('2m ago');
  });

  it('handles missing and malformed input', () => {
    expect(timeAgo(null)).toBe('');
    expect(timeAgo('not a date')).toBe('');
  });
});
