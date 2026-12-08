import {
  createContext, useCallback, useContext, useEffect, useRef, useState,
  type ReactNode,
} from "react";
import {
  universalApi,
  type AlgorithmRecommendation,
  type AutoMLJobStatus,
  type DatasetProfile,
  type TaskDetection,
  type TrainingRunHistoryItem,
  type UniversalDashboard,
  type UniversalDatasetSummary,
} from "../services/universalApi";

export const DEFAULT_DATASET_ID = "cartsense_default";
const STORAGE_KEY = "cartsense.activeDatasetId";

export interface DatasetDetailBundle {
  dataset: UniversalDatasetSummary;
  profile: DatasetProfile;
  task_detection: TaskDetection;
  recommended_algorithms: AlgorithmRecommendation[];
  latest_run: Record<string, any> | null;
}

interface WorkspaceContextValue {
  activeDatasetId: string;
  isDefaultWorkspace: boolean;
  datasets: UniversalDatasetSummary[];
  activeDetail: DatasetDetailBundle | null;
  activeDashboard: UniversalDashboard | null;
  activePreview: { columns: string[]; rows: Array<Record<string, any>> } | null;
  activeJob: AutoMLJobStatus | null;
  jobStartedAt: number | null;
  runs: TrainingRunHistoryItem[];
  loading: boolean;
  error: string;
  selectDataset: (datasetId: string) => void;
  refreshDatasets: (preferredId?: string) => Promise<UniversalDatasetSummary[]>;
  refreshActiveWorkspace: () => Promise<void>;
  startOneClickAutoML: (
    datasetId?: string,
    payload?: Parameters<typeof universalApi.analyzeTrain>[1],
  ) => Promise<AutoMLJobStatus | null>;
  cancelActiveJob: () => Promise<void>;
  clearError: () => void;
}

const WorkspaceContext = createContext<WorkspaceContextValue | undefined>(undefined);

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [activeDatasetId, setActiveDatasetId] = useState<string>(() => {
    try {
      return localStorage.getItem(STORAGE_KEY) || DEFAULT_DATASET_ID;
    } catch {
      return DEFAULT_DATASET_ID;
    }
  });
  const [datasets, setDatasets] = useState<UniversalDatasetSummary[]>([]);
  const [activeDetail, setActiveDetail] = useState<DatasetDetailBundle | null>(null);
  const [activeDashboard, setActiveDashboard] = useState<UniversalDashboard | null>(null);
  const [activePreview, setActivePreview] = useState<{ columns: string[]; rows: Array<Record<string, any>> } | null>(null);
  const [activeJob, setActiveJob] = useState<AutoMLJobStatus | null>(null);
  const [jobStartedAt, setJobStartedAt] = useState<number | null>(null);
  const [runs, setRuns] = useState<TrainingRunHistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const pollTimerRef = useRef<number | null>(null);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const refreshDatasets = useCallback(async (preferredId?: string) => {
    try {
      const res = await universalApi.listDatasets();
      setDatasets(res.datasets);
      const current = preferredId ?? activeDatasetId;
      if (current !== DEFAULT_DATASET_ID && !res.datasets.some((d) => d.dataset_id === current)) {
        setActiveDatasetId(DEFAULT_DATASET_ID);
        try { localStorage.setItem(STORAGE_KEY, DEFAULT_DATASET_ID); } catch { /* ignore */ }
      }
      return res.datasets;
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Failed to load datasets.");
      return [];
    }
  }, [activeDatasetId]);

  const loadUploadedWorkspace = useCallback(async (datasetId: string) => {
    if (!datasetId || datasetId === DEFAULT_DATASET_ID) {
      setActiveDetail(null);
      setActiveDashboard(null);
      setActivePreview(null);
      setActiveJob(null);
      setJobStartedAt(null);
      setRuns([]);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const [det, prev, dash, jobRes, runsRes] = await Promise.all([
        universalApi.getDataset(datasetId),
        universalApi.previewDataset(datasetId, 30),
        universalApi.getDashboard(datasetId),
        universalApi.getLatestJob(datasetId),
        universalApi.listRuns(datasetId),
      ]);
      setActiveDetail(det);
      setActivePreview(prev);
      setActiveDashboard(dash);
      setActiveJob(jobRes.job);
      if (jobRes.job && (jobRes.job.status === "queued" || jobRes.job.status === "running")) {
        setJobStartedAt((prevTime) => prevTime ?? (Date.parse(jobRes.job?.created_at || "") || Date.now()));
      }
      setRuns(runsRes.runs);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Failed to load dataset workspace.");
    } finally {
      setLoading(false);
    }
  }, []);

  const refreshActiveWorkspace = useCallback(async () => {
    await refreshDatasets();
    await loadUploadedWorkspace(activeDatasetId);
  }, [activeDatasetId, loadUploadedWorkspace, refreshDatasets]);

  const selectDataset = useCallback((datasetId: string) => {
    const next = datasetId || DEFAULT_DATASET_ID;
    stopPolling();
    setActiveDatasetId(next);
    setActiveJob(null);
    setJobStartedAt(null);
    try { localStorage.setItem(STORAGE_KEY, next); } catch { /* ignore */ }
  }, [stopPolling]);

  useEffect(() => {
    void refreshDatasets();
  }, [refreshDatasets]);

  useEffect(() => {
    stopPolling();
    void loadUploadedWorkspace(activeDatasetId);
    return () => stopPolling();
  }, [activeDatasetId, loadUploadedWorkspace, stopPolling]);

  useEffect(() => {
    stopPolling();
    if (!activeJob || activeDatasetId === DEFAULT_DATASET_ID) return;
    if (activeJob.status !== "queued" && activeJob.status !== "running") return;

    pollTimerRef.current = window.setTimeout(async () => {
      try {
        const updated = await universalApi.getJobStatus(activeJob.dataset_id, activeJob.run_id);
        setActiveJob(updated);
        if (updated.status === "completed" || updated.status === "failed" || updated.status === "cancelled") {
          await refreshDatasets();
          if (updated.dataset_id === activeDatasetId) {
            await loadUploadedWorkspace(updated.dataset_id);
          }
        }
      } catch {
        // Retry automatically on next render cycle if transient
      }
    }, 850);

    return () => stopPolling();
  }, [activeDatasetId, activeJob, loadUploadedWorkspace, refreshDatasets, stopPolling]);

  const startOneClickAutoML = useCallback(
    async (datasetId?: string, payload?: Parameters<typeof universalApi.analyzeTrain>[1]) => {
      const targetId = datasetId || activeDatasetId;
      if (!targetId || targetId === DEFAULT_DATASET_ID) return null;
      setError("");
      try {
        const job = await universalApi.analyzeTrain(targetId, payload);
        if (targetId !== activeDatasetId) {
          selectDataset(targetId);
        }
        setJobStartedAt(Date.now());
        setActiveJob(job);
        return job;
      } catch (cause) {
        setError(cause instanceof Error ? cause.message : "Failed to start training.");
        return null;
      }
    },
    [activeDatasetId, selectDataset],
  );

  const cancelActiveJob = useCallback(async () => {
    if (!activeJob || activeDatasetId === DEFAULT_DATASET_ID) return;
    try {
      const updated = await universalApi.cancelJob(activeJob.dataset_id, activeJob.run_id);
      setActiveJob(updated);
      await loadUploadedWorkspace(activeJob.dataset_id);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Failed to cancel training.");
    }
  }, [activeDatasetId, activeJob, loadUploadedWorkspace]);

  return (
    <WorkspaceContext.Provider
      value={{
        activeDatasetId,
        isDefaultWorkspace: activeDatasetId === DEFAULT_DATASET_ID,
        datasets,
        activeDetail,
        activeDashboard,
        activePreview,
        activeJob,
        jobStartedAt,
        runs,
        loading,
        error,
        selectDataset,
        refreshDatasets,
        refreshActiveWorkspace,
        startOneClickAutoML,
        cancelActiveJob,
        clearError: () => setError(""),
      }}
    >
      {children}
    </WorkspaceContext.Provider>
  );
}

export function useWorkspace() {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) throw new Error("useWorkspace must be used inside WorkspaceProvider.");
  return ctx;
}
