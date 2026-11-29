import React, { useEffect, useState } from 'react';
import {
  FaPhoneAlt, FaSpinner, FaExternalLinkAlt, FaExclamationTriangle, FaMapMarkerAlt, FaChevronDown, FaChevronRight,
} from 'react-icons/fa';
import toast from 'react-hot-toast';
import RiskBadge from './RiskBadge';
import { callSdma, getSdmaDirectory, getSdmaForPoint } from '../services/api';

/*
 * SDMA alert section: the disaster-management contacts covering a map dot
 * (state authority, district control room, toll-free 1070 / 1077, national
 * lines) and a "Call" button per number.
 *
 * Calls are REROUTED: Twilio rings the configured alert phone and announces
 * which authority / number the call was meant for, the risk and the place.
 * LEWS never dials an SDMA.
 */

const SOURCE_STYLE = {
  official: 'text-neon-green border-neon-green/40',
  press: 'text-neon-amber border-neon-amber/40',
  directory: 'text-gray-400 border-white/20',
};
const KIND_LABEL = {
  site: 'Live district point', live: 'Live risk point', recorded: 'Recorded landslide', pin: 'Map pin',
};

const ContactRow = ({ c, onCall, calling }) => (
  <div className="flex items-center justify-between gap-2 py-1.5">
    <div className="min-w-0">
      <div className="text-[11px] text-gray-200 truncate" title={c.label}>{c.label}</div>
      <div className="flex items-center gap-1.5 text-[10px]">
        <span className="font-mono text-neon-cyan">{c.number}</span>
        <a href={c.source} target="_blank" rel="noreferrer"
          className={`px-1 rounded border text-[8px] uppercase tracking-wide ${SOURCE_STYLE[c.source_type] || SOURCE_STYLE.directory}`}
          title={`Source (${c.source_type}): ${c.source}`}>
          {c.source_type}
        </a>
        {c.note && <span className="text-gray-500 truncate" title={c.note}>· {c.note}</span>}
      </div>
    </div>
    <button onClick={() => onCall(c)} disabled={!!calling}
      className="shrink-0 px-2 py-1 rounded-lg bg-neon-red/15 border border-neon-red/50 text-neon-red text-[10px] font-semibold flex items-center gap-1 hover:bg-neon-red/25 disabled:opacity-50"
      title="Rings YOUR phone (rerouted) and announces this authority, the risk and the place">
      {calling === c.id ? <FaSpinner className="animate-spin" /> : <FaPhoneAlt />} Call
    </button>
  </div>
);

const Block = ({ title, children }) => (
  <div className="p-3 rounded-xl bg-white/[0.03] border border-white/10">
    <span className="section-title block mb-1">{title}</span>
    <div className="divide-y divide-white/5">{children}</div>
  </div>
);

/** Shared call flow: confirm -> POST /sdma/call -> toast with the real outcome. */
export const useSdmaCall = (target, twilio) => {
  const [calling, setCalling] = useState(null);
  const call = async (c, authority) => {
    const to = twilio?.to ? `your phone (${twilio.to})` : 'your configured phone';
    const where = target?.name ? ` about "${target.name}"` : '';
    if (!window.confirm(
      `Place a REAL call to ${to}?\n\nIt is rerouted: the call was meant for ${authority ? `${authority} — ` : ''}`
      + `${c.label} (${c.number}), and Twilio will announce that${where}. LEWS does not dial the authority.`,
    )) return;
    setCalling(c.id);
    try {
      const r = await callSdma({
        contact_id: c.id,
        ...(target && Number.isFinite(target.lat) && { latitude: target.lat, longitude: target.lon }),
        ...(target?.name && { site_name: String(target.name).slice(0, 150) }),
        ...(target?.risk && { risk_level: target.risk }),
        ...(target?.probability != null && Number.isFinite(target.probability) && { probability: target.probability }),
      });
      const d = r.dispatch || {};
      if (r.sent) {
        toast.success(`Calling ${d.rerouted_to || 'your phone'} — rerouted from ${c.number}`
          + `${d.voice?.message?.includes('fallback') ? ' (trial account: generic message)' : ''}`, { duration: 7000 });
      } else if (r.mode === 'mock') {
        toast('Logged only — Twilio is not configured (mock mode)', { icon: '📝' });
      } else {
        toast.error(`Call NOT placed — ${d.detail || 'Twilio error'}`, { duration: 9000 });
      }
    } catch (e) {
      toast.error(e.message || 'Call failed');
    } finally {
      setCalling(null);
    }
  };
  return { calling, call };
};

const TwilioLine = ({ twilio }) => {
  if (!twilio) return null;
  const expired = /expired|upgrade/i.test(twilio.last_error || '');
  return (
    <div className={`text-[10px] leading-snug p-2 rounded-lg border ${expired
      ? 'border-neon-red/40 bg-neon-red/10 text-neon-red' : 'border-white/10 bg-black/30 text-gray-400'}`}>
      <FaPhoneAlt className="inline mr-1" />
      Calls ring {twilio.to ? <b>your phone {twilio.to}</b> : 'the configured phone'} (Twilio {twilio.mode}), never the authority.
      {twilio.last_error && (
        <span className="block mt-0.5">
          <FaExclamationTriangle className="inline mr-1" />
          Last Twilio error: {twilio.last_error}
          {expired && ' — upgrade the Twilio account (or put a new one in backend/.env) before calls can go through.'}
        </span>
      )}
    </div>
  );
};

/** The full NE directory (every state), callable. */
export const SdmaDirectory = ({ target = null, twilio = null, defaultOpen = null }) => {
  const [dir, setDir] = useState(null);
  const [open, setOpen] = useState(defaultOpen);
  const { calling, call } = useSdmaCall(target, twilio);
  useEffect(() => { getSdmaDirectory().then(setDir).catch(() => {}); }, []);
  if (!dir) return <p className="text-[11px] text-gray-500">Loading directory…</p>;
  return (
    <div className="space-y-2">
      {Object.entries(dir.states).map(([state, e]) => (
        <div key={state} className="rounded-lg border border-white/10">
          <button onClick={() => setOpen(open === state ? null : state)}
            className="w-full px-3 py-2 flex items-center justify-between text-left hover:bg-white/[0.03]">
            <span className="text-xs text-gray-200">{state} <span className="text-gray-500">· {e.short}</span></span>
            {open === state ? <FaChevronDown className="text-gray-500" /> : <FaChevronRight className="text-gray-500" />}
          </button>
          {open === state && (
            <div className="px-3 pb-2 divide-y divide-white/5">
              <p className="text-[10px] text-gray-500 py-1">{e.authority} · {e.address}{e.email ? ` · ${e.email}` : ''}</p>
              {e.contacts.map((c) => <ContactRow key={c.id} c={c} calling={calling} onCall={(x) => call(x, e.short)} />)}
              {Object.entries(e.districts || {}).map(([d, cs]) => cs.map((c) => (
                <ContactRow key={c.id} c={{ ...c, label: `${c.label}` }} calling={calling} onCall={(x) => call(x, `${e.short} · ${d}`)} />
              )))}
              {e.notes && <p className="text-[10px] text-neon-amber py-1">{e.notes}</p>}
            </div>
          )}
        </div>
      ))}
      <div className="rounded-lg border border-white/10 px-3 pb-2 divide-y divide-white/5">
        <span className="block text-xs text-gray-200 py-2">National &amp; toll-free</span>
        {[...dir.generic, ...dir.national].map((c) => (
          <ContactRow key={c.id} c={c} calling={calling} onCall={(x) => call(x, null)} />
        ))}
      </div>
      <p className="text-[10px] text-gray-500 leading-snug">Checked {dir.checked_on}. {dir.note}</p>
    </div>
  );
};

/** Alert section for one map dot. target: {lat, lon, name, kind, risk, probability, detail} */
const SdmaAlertPanel = ({ target, onUsePin = null }) => {
  const [info, setInfo] = useState(null);
  const [error, setError] = useState(null);
  const [showAll, setShowAll] = useState(false);
  const { calling, call } = useSdmaCall(target, info?.twilio);

  useEffect(() => {
    if (!target || !Number.isFinite(target.lat) || !Number.isFinite(target.lon)) return undefined;
    const ctl = new AbortController();
    setError(null);
    getSdmaForPoint(target.lat, target.lon, { signal: ctl.signal })
      .then((d) => !ctl.signal.aborted && setInfo(d))
      .catch((e) => !ctl.signal.aborted && setError(e.message));
    return () => ctl.abort();
  }, [target]);

  if (!target) return null;
  const a = info?.authority;
  return (
    <div className="space-y-3">
      <div className="p-3 rounded-xl bg-white/[0.03] border border-neon-red/30 space-y-1.5">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <span className="text-[9px] uppercase tracking-widest text-gray-500 font-mono">
              {KIND_LABEL[target.kind] || 'Dot'}
            </span>
            <div className="text-xs text-white font-semibold break-words">{target.name || 'Selected location'}</div>
          </div>
          {target.risk && <RiskBadge level={target.risk} score={target.probability} size="sm" />}
        </div>
        <div className="text-[10px] text-gray-400 flex items-center gap-1">
          <FaMapMarkerAlt className="text-neon-red" />
          {target.lat.toFixed(4)}, {target.lon.toFixed(4)}
          {info && (info.state
            ? <> · {info.district ? `${info.district} district, ` : ''}{info.state}</>
            : <span className="text-neon-amber"> · outside the covered NE region</span>)}
        </div>
        {target.detail && <p className="text-[10px] text-gray-500">{target.detail}</p>}
        {onUsePin && target.kind !== 'pin' && (
          <button onClick={onUsePin} className="text-[10px] text-neon-cyan hover:underline">Use the map pin instead</button>
        )}
      </div>

      <TwilioLine twilio={info?.twilio} />
      {error && <p className="text-xs text-neon-red">{error}</p>}
      {!info && !error && (
        <p className="text-[11px] text-gray-500 flex items-center gap-2"><FaSpinner className="animate-spin" /> Finding the authority…</p>
      )}

      {a && (
        <Block title={`${a.short} · ${info.state}`}>
          <p className="text-[10px] text-gray-500 py-1">
            {a.authority} · {a.address}{a.email ? ` · ${a.email}` : ''}{' '}
            {a.website && <a href={a.website} target="_blank" rel="noreferrer" className="text-neon-cyan">site <FaExternalLinkAlt className="inline" /></a>}
          </p>
          {a.contacts.map((c) => <ContactRow key={c.id} c={c} calling={calling} onCall={(x) => call(x, a.short)} />)}
          {a.notes && <p className="text-[10px] text-neon-amber py-1">{a.notes}</p>}
        </Block>
      )}
      {info?.district_contacts?.length > 0 && (
        <Block title={`${info.district} district`}>
          {info.district_contacts.map((c) => <ContactRow key={c.id} c={c} calling={calling} onCall={(x) => call(x, `${a?.short || ''} · ${info.district}`)} />)}
        </Block>
      )}
      {info && (
        <Block title="Toll-free & national">
          {[...info.generic, ...info.national].map((c) => (
            <ContactRow key={c.id} c={c} calling={calling} onCall={(x) => call(x, null)} />
          ))}
        </Block>
      )}

      <button onClick={() => setShowAll((v) => !v)} className="text-[11px] text-neon-cyan hover:underline flex items-center gap-1">
        {showAll ? <FaChevronDown /> : <FaChevronRight />} Full NE-India SDMA directory
      </button>
      {showAll && <SdmaDirectory target={target} twilio={info?.twilio} />}
      {info && <p className="text-[10px] text-gray-500 leading-snug">Directory checked {info.checked_on}. Numbers change — verify against the linked source.</p>}
    </div>
  );
};

export default SdmaAlertPanel;
