import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Line, LineChart,
  ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import ChartPanel from "./ChartPanel";
import type { UniversalDashboard } from "../services/universalApi";

const CLUSTER_COLORS = ["#FF6B35", "#1B9C63", "#2F76C7", "#C97A16", "#8B5CF6", "#EC4899"];

export default function DynamicChartCard({
  chart,
}: {
  chart: UniversalDashboard["charts"][number];
}) {
  return (
    <ChartPanel title={chart.title} description={chart.subtitle}>
      <div className="chart-area">
        <ResponsiveContainer width="100%" height="100%">
          {chart.kind === "bar" ? (
            <BarChart data={chart.data} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#E8E1D7" />
              <XAxis dataKey={chart.x_key} tick={{ fill: "#8A909B", fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill: "#8A909B", fontSize: 11 }} axisLine={false} tickLine={false} />
              <Tooltip />
              <Bar dataKey={chart.y_keys[0]} fill="#FF6B35" radius={[6, 6, 0, 0]} />
            </BarChart>
          ) : chart.kind === "scatter" ? (
            <ScatterChart margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid stroke="#E8E1D7" />
              <XAxis type="number" dataKey="x" name={chart.x_label} tick={{ fill: "#8A909B", fontSize: 11 }} />
              <YAxis type="number" dataKey="y" name={chart.y_label} tick={{ fill: "#8A909B", fontSize: 11 }} />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              <Scatter data={chart.data} fill="#FF6B35" />
            </ScatterChart>
          ) : chart.kind === "cluster_scatter" ? (
            <ScatterChart margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid stroke="#E8E1D7" />
              <XAxis type="number" dataKey="pc1" name="PC 1" tick={{ fill: "#8A909B", fontSize: 11 }} />
              <YAxis type="number" dataKey="pc2" name="PC 2" tick={{ fill: "#8A909B", fontSize: 11 }} />
              <ZAxis range={[45, 45]} />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              <Scatter data={chart.data}>
                {chart.data.map((pt, idx) => (
                  <Cell key={idx} fill={pt.cluster === -1 ? "#8A909B" : CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length]} />
                ))}
              </Scatter>
            </ScatterChart>
          ) : chart.kind === "forecast" ? (
            <LineChart data={chart.data} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#E8E1D7" />
              <XAxis dataKey="date" tick={{ fill: "#8A909B", fontSize: 10 }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill: "#8A909B", fontSize: 11 }} axisLine={false} tickLine={false} />
              <Tooltip />
              <Line type="monotone" dataKey="actual" name="Actual" stroke="#1C1E21" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="forecast" name="Forecast" stroke="#FF6B35" strokeWidth={2.5} dot={false} />
            </LineChart>
          ) : (
            <AreaChart data={chart.data} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#E8E1D7" />
              <XAxis dataKey={chart.x_key} tick={{ fill: "#8A909B", fontSize: 10 }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill: "#8A909B", fontSize: 11 }} axisLine={false} tickLine={false} />
              <Tooltip />
              <Area type="monotone" dataKey={chart.y_keys[0]} stroke="#FF6B35" fill="rgba(255,107,53,0.18)" />
            </AreaChart>
          )}
        </ResponsiveContainer>
      </div>
    </ChartPanel>
  );
}
