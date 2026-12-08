import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Line, LineChart,
  ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import ChartPanel from "./ChartPanel";
import type { UniversalDashboard } from "../services/universalApi";

const CLUSTER_COLORS = ["#FF5A1F", "#22B573", "#3B82F6", "#E6A23C", "#A855F7", "#EC4899"];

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
              <CartesianGrid vertical={false} stroke="#D8D1C7" />
              <XAxis dataKey={chart.x_key} tick={{ fill: "#6E737D", fontSize: 10 }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill: "#6E737D", fontSize: 10 }} axisLine={false} tickLine={false} />
              <Tooltip />
              <Bar dataKey={chart.y_keys[0]} fill="#FF5A1F" radius={[6, 6, 0, 0]} />
            </BarChart>
          ) : chart.kind === "scatter" ? (
            <ScatterChart margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid stroke="#D8D1C7" />
              <XAxis type="number" dataKey="x" name={chart.x_label} tick={{ fill: "#6E737D", fontSize: 10 }} />
              <YAxis type="number" dataKey="y" name={chart.y_label} tick={{ fill: "#6E737D", fontSize: 10 }} />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              <Scatter data={chart.data} fill="#FF5A1F" />
            </ScatterChart>
          ) : chart.kind === "cluster_scatter" ? (
            <ScatterChart margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid stroke="#D8D1C7" />
              <XAxis type="number" dataKey="pc1" name="PC 1" tick={{ fill: "#6E737D", fontSize: 10 }} />
              <YAxis type="number" dataKey="pc2" name="PC 2" tick={{ fill: "#6E737D", fontSize: 10 }} />
              <ZAxis range={[45, 45]} />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              <Scatter data={chart.data}>
                {chart.data.map((pt, idx) => (
                  <Cell key={idx} fill={pt.cluster === -1 ? "#777B84" : CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length]} />
                ))}
              </Scatter>
            </ScatterChart>
          ) : chart.kind === "forecast" ? (
            <LineChart data={chart.data} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#D8D1C7" />
              <XAxis dataKey="date" tick={{ fill: "#6E737D", fontSize: 9 }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill: "#6E737D", fontSize: 10 }} axisLine={false} tickLine={false} />
              <Tooltip />
              <Line type="monotone" dataKey="actual" name="Actual" stroke="#17181B" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="forecast" name="Forecast" stroke="#FF5A1F" strokeWidth={2.5} dot={false} />
            </LineChart>
          ) : (
            <AreaChart data={chart.data} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#D8D1C7" />
              <XAxis dataKey={chart.x_key} tick={{ fill: "#6E737D", fontSize: 9 }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill: "#6E737D", fontSize: 10 }} axisLine={false} tickLine={false} />
              <Tooltip />
              <Area type="monotone" dataKey={chart.y_keys[0]} stroke="#FF5A1F" fill="rgba(255,90,31,0.22)" />
            </AreaChart>
          )}
        </ResponsiveContainer>
      </div>
    </ChartPanel>
  );
}
