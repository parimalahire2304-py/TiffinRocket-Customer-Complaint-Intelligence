import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { api, ApiError } from '../services/api';
import type { DatasetMeta, OverviewResponse, SchemaInfo } from '../types/api';

interface ActiveDatasetContextValue {
  activeDataset: DatasetMeta | null;
  datasets: DatasetMeta[];
  schemaInfo: SchemaInfo | null;
  overview: OverviewResponse | null;
  modelVersion: string | null;
  loading: boolean;
  switching: boolean;
  error: string | null;
  notice: string | null;
  clearNotice: () => void;
  refreshAll: () => Promise<void>;
  activateDataset: (datasetId: string) => Promise<boolean>;
  resetToDefault: () => Promise<boolean>;
  deleteUploadedDataset: (datasetId: string) => Promise<boolean>;
  refreshDatasetsList: () => Promise<void>;
}

const ActiveDatasetContext = createContext<ActiveDatasetContextValue | null>(null);

export function ActiveDatasetProvider({ children }: { children: React.ReactNode }) {
  const [activeDataset, setActiveDataset] = useState<DatasetMeta | null>(null);
  const [datasets, setDatasets] = useState<DatasetMeta[]>([]);
  const [schemaInfo, setSchemaInfo] = useState<SchemaInfo | null>(null);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [modelVersion, setModelVersion] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [switching, setSwitching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Monotonic request ID prevents stale responses from overwriting newer active datasets.
  const requestSeq = useRef(0);

  const loadSnapshot = useCallback(async (isSwitch = false) => {
    const seq = ++requestSeq.current;
    if (isSwitch) {
      setSwitching(true);
    } else {
      setLoading(true);
    }
    setError(null);

    try {
      const [healthRes, listRes, overviewRes] = await Promise.all([
        api.health(),
        api.listDatasets(),
        api.getOverview(),
      ]);
      if (seq !== requestSeq.current) return;
      setModelVersion(healthRes.model_version);
      setDatasets(listRes.datasets);
      setSchemaInfo(listRes.schema_info);
      setOverview(overviewRes);
      setActiveDataset(overviewRes.dataset);
    } catch (err) {
      if (seq !== requestSeq.current) return;
      setError(err instanceof ApiError ? err.message : 'Failed to load data from backend.');
    } finally {
      if (seq === requestSeq.current) {
        setLoading(false);
        setSwitching(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadSnapshot(false);
  }, [loadSnapshot]);

  const refreshDatasetsList = useCallback(async () => {
    try {
      const listRes = await api.listDatasets();
      setDatasets(listRes.datasets);
      setSchemaInfo(listRes.schema_info);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to refresh dataset list.');
    }
  }, []);

  const runActivation = useCallback(
    async (
      action: () => Promise<DatasetMeta>,
      successMsg: (meta: DatasetMeta) => string,
      fallbackError: string,
    ): Promise<boolean> => {
      setSwitching(true);
      setError(null);
      setNotice(null);
      // Invalidate stale overview immediately so old numbers never flash as the new dataset.
      setOverview(null);
      try {
        const meta = await action();
        await loadSnapshot(true);
        setNotice(successMsg(meta));
        return true;
      } catch (err) {
        setError(err instanceof ApiError ? err.message : fallbackError);
        await loadSnapshot(true);
        return false;
      }
    },
    [loadSnapshot],
  );

  const activateDataset = useCallback(
    (datasetId: string) =>
      runActivation(
        () => api.activateDataset(datasetId),
        (meta) => `Activated "${meta.name}" (${meta.row_count.toLocaleString()} reviews). All pages refreshed.`,
        'Failed to activate dataset.',
      ),
    [runActivation],
  );

  const resetToDefault = useCallback(
    () =>
      runActivation(
        () => api.activateDefault(),
        (meta) => `Switched back to "${meta.name}" (${meta.row_count.toLocaleString()} reviews).`,
        'Failed to switch back to default dataset.',
      ),
    [runActivation],
  );

  const deleteUploadedDataset = useCallback(
    async (datasetId: string): Promise<boolean> => {
      setError(null);
      setNotice(null);
      try {
        await api.deleteDataset(datasetId);
        await loadSnapshot(true);
        setNotice('Removed temporary uploaded dataset.');
        return true;
      } catch (err) {
        setError(err instanceof ApiError ? err.message : 'Failed to remove dataset.');
        return false;
      }
    },
    [loadSnapshot],
  );

  const clearNotice = useCallback(() => setNotice(null), []);

  const value = useMemo<ActiveDatasetContextValue>(
    () => ({
      activeDataset,
      datasets,
      schemaInfo,
      overview,
      modelVersion,
      loading,
      switching,
      error,
      notice,
      clearNotice,
      refreshAll: () => loadSnapshot(false),
      activateDataset,
      resetToDefault,
      deleteUploadedDataset,
      refreshDatasetsList,
    }),
    [
      activeDataset,
      datasets,
      schemaInfo,
      overview,
      modelVersion,
      loading,
      switching,
      error,
      notice,
      clearNotice,
      loadSnapshot,
      activateDataset,
      resetToDefault,
      deleteUploadedDataset,
      refreshDatasetsList,
    ],
  );

  return <ActiveDatasetContext.Provider value={value}>{children}</ActiveDatasetContext.Provider>;
}

export function useActiveDataset(): ActiveDatasetContextValue {
  const ctx = useContext(ActiveDatasetContext);
  if (!ctx) {
    throw new Error('useActiveDataset must be used within ActiveDatasetProvider');
  }
  return ctx;
}
