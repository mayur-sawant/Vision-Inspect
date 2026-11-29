import { Link, Route, Routes } from 'react-router-dom';
import Layout from './components/Layout';
import { Empty } from './components/ui';
import { SystemProvider } from './hooks/useApi';
import Dashboard from './pages/Dashboard';
import History from './pages/History';
import InspectionResult from './pages/InspectionResult';
import ModelPerformance from './pages/ModelPerformance';
import NewInspection from './pages/NewInspection';
import Reports from './pages/Reports';

export default function App() {
  return (
    <SystemProvider>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Dashboard />} />
          <Route path="inspect" element={<NewInspection />} />
          <Route path="inspections/:id" element={<InspectionResult />} />
          <Route path="history" element={<History />} />
          <Route path="performance" element={<ModelPerformance />} />
          <Route path="reports" element={<Reports />} />
          <Route
            path="*"
            element={<Empty icon="alert" title="Page not found" action={<Link className="btn btn-primary" to="/">Go to dashboard</Link>} />}
          />
        </Route>
      </Routes>
    </SystemProvider>
  );
}
