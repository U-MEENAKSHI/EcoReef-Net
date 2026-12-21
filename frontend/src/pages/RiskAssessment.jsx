import { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { AlertTriangle, ShieldCheck, ThermometerSun, Leaf, RefreshCcw } from 'lucide-react';
import axios from 'axios';

const API_BASE = (import.meta.env.VITE_API_URL || '/flask').replace(/\/+$/, '');

const RiskAssessment = () => {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [riskScore, setRiskScore] = useState(0);
  const [riskLevel, setRiskLevel] = useState('No Data');
  const [totals, setTotals] = useState({ healthy: 0, bleached: 0, dead: 0, total: 0, records: 0 });

  useEffect(() => {
    const fetchRecords = async () => {
      setError(null);
      try {
        const response = await axios.get(`${API_BASE}/api/records`);
        const records = Array.isArray(response.data?.records) ? response.data.records : [];

        let healthy = 0;
        let bleached = 0;
        let dead = 0;

        records.forEach((r) => {
          healthy += Number(r.counts?.healthy ?? r.counts?.['Healthy Coral'] ?? 0) || 0;
          bleached += Number(r.counts?.bleached ?? r.counts?.['Bleached Coral'] ?? 0) || 0;
          dead += Number(r.counts?.dead ?? r.counts?.['Dead Coral'] ?? 0) || 0;
        });

        const total = healthy + bleached + dead;
        setTotals({ healthy, bleached, dead, total, records: records.length });

        if (total > 0) {
          const score = Math.min(1, Math.max(0, (bleached * 0.5 + dead * 1.0) / total));
          setRiskScore(score);
          if (score > 0.6) setRiskLevel('Critical Risk');
          else if (score > 0.3) setRiskLevel('Moderate Risk');
          else setRiskLevel('Low Risk');
        } else {
          setRiskScore(0);
          setRiskLevel('No Data');
        }
      } catch (err) {
        console.error('Failed to fetch records:', err);
        setError(err.response?.data?.error || err.message || 'Unable to load records from backend.');
        setRiskScore(0);
        setRiskLevel('Unavailable');
      } finally {
        setLoading(false);
      }
    };
    fetchRecords();
  }, []);

  const gaugeRotation = Math.min(180, Math.max(0, riskScore * 180));
  const riskColorClass =
    riskLevel === 'Critical Risk'
      ? 'text-red-400'
      : riskLevel === 'Moderate Risk'
      ? 'text-amber-400'
      : riskLevel === 'Low Risk'
      ? 'text-emerald-400'
      : 'text-slate-400';

  if (loading) {
    return (
      <div className="pt-24 pb-12 flex justify-center items-center min-h-screen text-accent-cyan">
        <RefreshCcw className="w-10 h-10 animate-spin" />
      </div>
    );
  }

  return (
    <motion.div 
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="pt-24 pb-12 px-6 max-w-4xl mx-auto min-h-screen flex flex-col gap-8"
    >
      <div className="text-center mb-6">
        <h1 className="text-4xl font-bold mb-4">Ecological Risk Assessment</h1>
        <p className="text-slate-400">Automated conservation intelligence based on latest database aggregation.</p>
      </div>

      {/* Hero Metric */}
      <div className="glass-panel p-10 flex flex-col items-center justify-center relative overflow-hidden">
        
        {/* Gauge Background Elements */}
        <div className="absolute top-0 right-0 w-64 h-64 bg-accent-cyan/10 rounded-full blur-3xl -mr-20 -mt-20"></div>
        <div className="absolute bottom-0 left-0 w-64 h-64 bg-status-bleached/10 rounded-full blur-3xl -ml-20 -mb-20"></div>

        <h3 className="text-lg text-slate-400 uppercase tracking-widest font-semibold mb-8">System Threat Level</h3>

        {/* Semi-circle Gauge */}
        <div className="relative w-[300px] h-[165px] mb-4">
          <svg viewBox="0 0 300 165" className="w-full h-full overflow-visible">
            {/* Low Risk: 0.00 - 0.30 */}
            <path
              d="M 30 150 A 120 120 0 0 1 79.47 52.92"
              fill="none"
              stroke="#059669"
              strokeWidth="18"
              strokeLinecap="butt"
            />
            {/* Moderate Risk: 0.30 - 0.60 */}
            <path
              d="M 79.47 52.92 A 120 120 0 0 1 187.08 35.87"
              fill="none"
              stroke="#f59e0b"
              strokeWidth="18"
              strokeLinecap="butt"
            />
            {/* Critical Risk: 0.60 - 1.00 */}
            <path
              d="M 187.08 35.87 A 120 120 0 0 1 270 150"
              fill="none"
              stroke="#dc2626"
              strokeWidth="18"
              strokeLinecap="butt"
            />
            {/* Needle */}
            <g
              style={{
                transform: `rotate(${gaugeRotation - 90}deg)`,
                transformOrigin: '150px 150px',
                transition: 'transform 1000ms ease-out',
              }}
            >
              <line x1="150" y1="150" x2="150" y2="42" stroke="#ffffff" strokeWidth="6" strokeLinecap="round" />
            </g>
            <circle cx="150" cy="150" r="11" fill="#00f0ff" stroke="#0a1d33" strokeWidth="4" />
          </svg>
        </div>

        <div className={`text-4xl font-display font-bold mb-2 ${riskColorClass}`}>{riskLevel}</div>
        <div className="text-slate-400 font-mono tracking-widest text-sm">INDEX: {riskScore.toFixed(3)}</div>
        {error ? (
          <div className="mt-4 px-4 py-2 rounded-lg bg-red-900/40 border border-red-500/40 text-red-200 text-sm">
            {error}
          </div>
        ) : (
          <div className="mt-4 text-xs text-slate-400 font-mono">
            Based on {totals.records} scan(s): {totals.healthy} healthy, {totals.bleached} bleached, {totals.dead} dead ({totals.total} total)
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
        {/* Formula Breakdown */}
        <div className="glass-panel p-8">
          <h3 className="text-xl font-bold flex items-center gap-3 mb-6">
            <ThermometerSun className="text-accent-teal" /> Mathematics
          </h3>
          <p className="text-sm text-slate-400 mb-6 leading-relaxed">
            The Ecological Risk Index (0.0 to 1.0) calculates severity based on population ratios. Dead coral carries a 1.0 weight, while bleached coral carries a 0.5 weight.
          </p>
          
          <div className="bg-ocean-900/80 p-4 rounded-xl border border-ocean-700 font-mono text-sm text-center shadow-inner overflow-x-auto text-slate-300">
            <span className="text-accent-cyan">Index</span> = (
              <span className="text-amber-400">Bleached</span>×0.5 + <span className="text-red-400">Dead</span>×1.0
            ) / <span className="text-emerald-400">Total_Population</span>
          </div>
          
          <div className="mt-6 flex flex-col gap-3">
            <div className="flex justify-between text-sm border-b border-ocean-700 pb-2">
              <span className="text-emerald-400">Low Risk</span><span>0.00 - 0.30</span>
            </div>
            <div className="flex justify-between text-sm border-b border-ocean-700 pb-2">
              <span className="text-amber-400">Moderate Risk</span><span>0.31 - 0.60</span>
            </div>
            <div className="flex justify-between text-sm">
              <span className="text-red-400">Critical Risk</span><span>0.61 - 1.00</span>
            </div>
          </div>
        </div>

        {/* AI Recommendations */}
        <div className="glass-panel p-8">
          <h3 className="text-xl font-bold flex items-center gap-3 mb-6">
            <ShieldCheck className="text-accent-cyan" /> AI Recommendations
          </h3>
          
          <div className="space-y-4">
            <div className="flex gap-4 p-4 rounded-xl bg-orange-900/20 border border-orange-500/30">
              <AlertTriangle className="text-orange-500 shrink-0 w-6 h-6" />
              <div>
                <h4 className="font-semibold text-orange-200 mb-1">Diver Intervention Required</h4>
                <p className="text-sm text-slate-400">Elevated bleaching indicates potential thermal stress. Schedule physical water temperature and salinity sampling.</p>
              </div>
            </div>

            <div className="flex gap-4 p-4 rounded-xl bg-emerald-900/20 border border-emerald-500/30">
              <Leaf className="text-emerald-500 shrink-0 w-6 h-6" />
              <div>
                <h4 className="font-semibold text-emerald-200 mb-1">Ecological Fencing</h4>
                <p className="text-sm text-slate-400">Implement temporary tourist/diving restrictions around coordinates showing &gt;30% bleaching to reduce mechanical stress.</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  );
};

export default RiskAssessment;
