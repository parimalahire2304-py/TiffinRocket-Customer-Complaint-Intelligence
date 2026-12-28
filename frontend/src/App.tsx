import { useState } from 'react';
import { Layout, type PageId } from './components/Layout';
import { ActiveDatasetProvider } from './hooks/useActiveDataset';
import { OverviewPage } from './pages/OverviewPage';
import { ClassifyPage } from './pages/ClassifyPage';
import { DatasetsPage } from './pages/DatasetsPage';
import { ExplorerPage } from './pages/ExplorerPage';
import { WeeklyReportPage } from './pages/WeeklyReportPage';
import { ModelInfoPage } from './pages/ModelInfoPage';

export function App() {
  const [activePage, setActivePage] = useState<PageId>('overview');

  return (
    <ActiveDatasetProvider>
      <Layout activePage={activePage} onNavigate={setActivePage}>
        {activePage === 'overview' && <OverviewPage onNavigate={setActivePage} />}
        {activePage === 'classify' && <ClassifyPage />}
        {activePage === 'datasets' && <DatasetsPage onNavigate={setActivePage} />}
        {activePage === 'explorer' && <ExplorerPage />}
        {activePage === 'weekly' && <WeeklyReportPage />}
        {activePage === 'model' && <ModelInfoPage />}
      </Layout>
    </ActiveDatasetProvider>
  );
}

export default App;
