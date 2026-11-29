import React, { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  FaTimes, FaSpinner, FaCheckCircle, FaTimesCircle, FaExclamationTriangle,
  FaExternalLinkAlt, FaGlobe, FaCode, FaSatellite,
} from 'react-icons/fa';
import { timeAgo } from '../utils/helpers';

const DEFAULT_CATALOGUE = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products';

const utc = (iso) => {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? '—' : `${d.toISOString().replace('T', ' ').slice(0, 19)} UTC`;
};
const ist = (iso) => {
  const d = new Date(iso);
  if (!iso || Number.isNaN(d.getTime())) return '';
  return `${d.toLocaleString('en-IN', {
    timeZone: 'Asia/Kolkata', day: '2-digit', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
  })} IST`;
};

// Ray-casting point-in-polygon on a GeoJSON ring of [lon, lat] pairs.
const inRing = (x, y, ring) => {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i, i += 1) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
};
const inFootprint = (lon, lat, gj) => {
  if (!gj || lon == null || lat == null) return null;
  const polys = gj.type === 'Polygon' ? [gj.coordinates] : gj.type === 'MultiPolygon' ? gj.coordinates : [];
  if (!polys.length) return null;
  return polys.some((p) => inRing(lon, lat, p[0]) && !p.slice(1).some((hole) => inRing(lon, lat, hole)));
};

/** ESA's own map viewer, opened on the pin, the acquisition day and the Sentinel-1 VV+VH dataset. */
export const copernicusBrowserUrl = (lat, lon, iso) => {
  const day = (iso || '').slice(0, 10);
  if (!day || lat == null || lon == null) return null;
  const p = new URLSearchParams({
    zoom: '11', lat: Number(lat).toFixed(5), lng: Number(lon).toFixed(5),
    themeId: 'DEFAULT-THEME', datasetId: 'S1_CDAS_IW_VVVH', layerId: '8_RGB-RATIO',
    dateMode: 'SINGLE', fromTime: `${day}T00:00:00.000Z`, toTime: `${day}T23:59:59.999Z`,
  });
  return `https://browser.dataspace.copernicus.eu/?${p.toString()}`;
};

const MODE = { IW: 'Interferometric Wide swath', EW: 'Extra Wide swath', SM: 'Stripmap', WV: 'Wave' };

const Row = ({ label, children }) => (
  <div className="flex justify-between gap-4 py-1.5 border-b border-white/5 last:border-0">
    <span className="text-gray-500 shrink-0">{label}</span>
    <span className="text-gray-200 text-right min-w-0">{children}</span>
  </div>
);

const Check = ({ ok, title, detail }) => (
  <div className="flex items-start gap-2 py-1">
    {ok === true && <FaCheckCircle className="text-neon-green mt-0.5 shrink-0" />}
    {ok === false && <FaTimesCircle className="text-neon-red mt-0.5 shrink-0" />}
    {ok == null && <FaExclamationTriangle className="text-neon-amber mt-0.5 shrink-0" />}
    <div className="min-w-0">
      <span className="text-gray-200">{title}</span>
      {detail && <span className="block text-[10px] text-gray-500 break-all">{detail}</span>}
    </div>
  </div>
);

/**
 * ESA's catalogue record for the Sentinel-1 scene LEWS used, fetched by the
 * browser straight from ESA (not through the LEWS backend), checked against
 * what the snapshot panel claims, and shown as a readable card.
 */
const SceneRecordModal = ({ snap, onClose }) => {
  const sceneId = snap?.scene_id;
  const base = (snap?.catalogue_url || '').split('?')[0] || DEFAULT_CATALOGUE;
  const [state, setState] = useState({ loading: true });

  useEffect(() => {
    if (!sceneId) return undefined;
    let cancelled = false;
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 20000);
    setState({ loading: true });
    const url = `${base}?$filter=${encodeURIComponent(`Name eq '${sceneId}'`)}&$expand=Attributes`;
    fetch(url, { signal: ctl.signal })
      .then((r) => {
        if (!r.ok) throw new Error(`ESA answered HTTP ${r.status}`);
        return r.json();
      })
      .then((j) => {
        if (cancelled) return;
        const rec = (j.value || [])[0] || null;
        setState({ loading: false, rec, notFound: !rec, fetchedAt: new Date().toISOString() });
      })
      .catch((e) => {
        if (cancelled) return;
        setState({ loading: false, error: e.name === 'AbortError' ? 'no answer within 20 s' : e.message });
      });
    return () => { cancelled = true; clearTimeout(timer); ctl.abort(); };
  }, [sceneId, base]);

  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const { rec } = state;
  const attr = {};
  (rec?.Attributes || []).forEach((a) => { attr[a.Name] = a.Value; });
  const start = rec?.ContentDate?.Start;
  const end = rec?.ContentDate?.End;
  const secs = start && end ? (new Date(end) - new Date(start)) / 1000 : null;

  // The three checks that make this a verification, not just a lookup.
  const nameOk = rec ? rec.Name === sceneId : null;
  const dt = rec && snap?.acquired ? Math.abs(new Date(start) - new Date(snap.acquired)) / 1000 : null;
  const timeOk = dt == null ? null : dt <= 1;
  const coverOk = rec ? inFootprint(snap?.longitude, snap?.latitude, rec.GeoFootprint) : null;
  const allOk = nameOk === true && timeOk === true && coverOk === true;

  const md5 = (rec?.Checksum || []).find((c) => c.Algorithm === 'MD5')?.Value;
  const sizeGb = rec?.ContentLength ? (rec.ContentLength / 1e9).toFixed(2) : null;
  const browser = copernicusBrowserUrl(snap?.latitude, snap?.longitude, start || snap?.acquired);

  // Portal to <body>: the snapshot panel's backdrop blur would otherwise make
  // this `fixed` overlay position itself inside the panel, not the viewport.
  return createPortal(
    <div className="fixed inset-0 z-[1000] bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={onClose} role="dialog" aria-modal="true" aria-label="ESA catalogue record">
      <div className="w-full max-w-2xl max-h-[90vh] overflow-y-auto rounded-xl border border-white/10 bg-void-900 shadow-glass"
        onClick={(e) => e.stopPropagation()}>
        {/* header */}
        <div className="flex items-start justify-between gap-3 px-5 py-4 border-b border-white/10">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <FaSatellite className="text-neon-amber" />
              <span className="font-display text-xs uppercase tracking-widest text-white">ESA catalogue record</span>
            </div>
            <p className="text-[11px] text-gray-500 mt-1">
              Your browser fetched this straight from ESA&apos;s Copernicus Data Space catalogue, not through LEWS.
              {state.fetchedAt ? ` Fetched ${timeAgo(state.fetchedAt)}.` : ''}
            </p>
          </div>
          <button onClick={onClose} aria-label="Close"
            className="p-1.5 rounded-lg text-gray-400 hover:text-white hover:bg-white/10">
            <FaTimes />
          </button>
        </div>

        <div className="px-5 py-4 text-[11px] space-y-4">
          <p className="font-mono text-[10px] text-gray-400 break-all">{sceneId}</p>

          {state.loading && (
            <div className="py-10 flex flex-col items-center gap-3 text-gray-500">
              <FaSpinner className="animate-spin text-neon-cyan text-2xl" />
              <span>Asking ESA&apos;s catalogue for this scene…</span>
            </div>
          )}

          {!state.loading && state.error && (
            <div className="p-3 rounded-lg border border-neon-amber/40 bg-neon-amber/10 text-neon-amber">
              Couldn&apos;t reach ESA&apos;s catalogue ({state.error}). Try again in a moment, or open the raw record below.
            </div>
          )}

          {!state.loading && state.notFound && (
            <div className="p-3 rounded-lg border border-neon-red/40 bg-neon-red/10 text-neon-red">
              ESA&apos;s catalogue has no product with this name.
            </div>
          )}

          {rec && (
            <>
              {/* verdict + checks */}
              <div className={`p-3 rounded-lg border ${allOk
                ? 'border-neon-green/40 bg-neon-green/10' : 'border-neon-amber/40 bg-neon-amber/10'}`}>
                <div className={`font-semibold mb-1 ${allOk ? 'text-neon-green' : 'text-neon-amber'}`}>
                  {allOk ? 'Verified: ESA confirms this is the image LEWS used'
                    : 'Partly verified: one or more checks did not pass'}
                </div>
                <Check ok={nameOk} title="The scene exists in ESA's catalogue under the same name" />
                <Check ok={timeOk}
                  title={timeOk ? 'Acquisition time matches what LEWS shows'
                    : timeOk === false ? 'Acquisition time differs from what LEWS shows' : 'LEWS recorded no acquisition time to compare'}
                  detail={timeOk === false ? `ESA ${utc(start)} vs LEWS ${utc(snap.acquired)}` : utc(start)} />
                <Check ok={coverOk}
                  title={coverOk ? "The pass's footprint covers the pin"
                    : coverOk === false ? "The pass's footprint does not cover the pin" : 'No footprint to test against the pin'}
                  detail={`pin ${Number(snap.latitude).toFixed(4)}, ${Number(snap.longitude).toFixed(4)}`} />
              </div>

              {/* the record, readable */}
              <div>
                <span className="section-title">What ESA records</span>
                <div className="mt-2">
                  <Row label="Satellite">
                    {attr.platformSerialIdentifier ? `Sentinel-1${attr.platformSerialIdentifier}` : 'Sentinel-1'}
                    {attr.instrumentShortName ? ` · C-band ${attr.instrumentShortName}` : ''}
                  </Row>
                  <Row label="Imaged">
                    <span className="font-mono">{utc(start)}</span>
                    <span className="block text-[10px] text-gray-500">
                      {ist(start)}{secs != null ? ` · ${secs.toFixed(0)} s strip` : ''}{start ? ` · ${timeAgo(start)}` : ''}
                    </span>
                  </Row>
                  <Row label="Mode">
                    {attr.operationalMode || '—'}{MODE[attr.operationalMode] ? ` · ${MODE[attr.operationalMode]}` : ''}
                  </Row>
                  <Row label="Product">
                    {attr.productType || '—'}
                    <span className="block text-[10px] text-gray-500">
                      {attr.processingLevel === 'LEVEL1' ? 'Level-1 ' : ''}ground-range detected radar image
                    </span>
                  </Row>
                  <Row label="Polarisation">{(attr.polarisationChannels || '—').replace('&', ' + ')}</Row>
                  <Row label="Orbit">
                    {attr.orbitDirection ? `${attr.orbitDirection.toLowerCase()} pass` : '—'}
                    {attr.relativeOrbitNumber != null ? ` · track ${attr.relativeOrbitNumber}` : ''}
                    {attr.orbitNumber != null ? ` · orbit ${attr.orbitNumber}` : ''}
                  </Row>
                  <Row label="Processed">
                    <span className="font-mono">{utc(attr.processingDate)}</span>
                    {attr.timeliness && <span className="block text-[10px] text-gray-500">{attr.timeliness} product</span>}
                  </Row>
                  <Row label="Published by ESA"><span className="font-mono">{utc(rec.PublicationDate)}</span></Row>
                  <Row label="File">
                    {sizeGb ? `${sizeGb} GB` : '—'} · {rec.Online ? 'online, downloadable' : 'archived (offline)'}
                  </Row>
                  {md5 && <Row label="MD5 checksum"><span className="font-mono text-[10px] break-all">{md5}</span></Row>}
                  <Row label="ESA product ID"><span className="font-mono text-[10px] break-all">{rec.Id}</span></Row>
                </div>
              </div>
            </>
          )}

          {/* onward links */}
          <div className="pt-1 space-y-2">
            {browser && (
              <div>
                <a href={browser} target="_blank" rel="noreferrer"
                  className="inline-flex items-center gap-1.5 text-neon-cyan hover:underline">
                  <FaGlobe className="text-[11px]" /> See this pass&apos;s imagery in ESA&apos;s Copernicus Browser
                  <FaExternalLinkAlt className="text-[9px]" />
                </a>
                <p className="text-[10px] text-gray-500 mt-0.5">
                  Opens ESA&apos;s map on the pin for that day, with the Sentinel-1 radar layer. When it asks,
                  choose &quot;Use anonymously&quot; or log in with a free account.
                </p>
              </div>
            )}
            {snap?.catalogue_url && (
              <a href={snap.catalogue_url} target="_blank" rel="noreferrer"
                className="inline-flex items-center gap-1.5 text-gray-400 hover:text-gray-200 hover:underline">
                <FaCode className="text-[11px]" /> Raw catalogue record (JSON, for developers)
              </a>
            )}
          </div>
        </div>
      </div>
    </div>,
    document.body,
  );
};

export default SceneRecordModal;
