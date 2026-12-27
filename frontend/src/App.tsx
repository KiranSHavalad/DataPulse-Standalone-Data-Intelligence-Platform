import { useEffect, useRef, useState, type FormEvent } from 'react'
import {
  analyzeDataset,
  getApiHealth,
  listDatasets,
  listModels,
  trainModel,
  uploadDataset,
  type AnalysisResult,
  type ColumnProfile,
  type Dataset,
  type Model,
  type TrainingRequest,
} from './api'
import CatalogPage from './CatalogPage'
import './App.css'

type View = 'overview' | 'datasets' | 'models' | 'catalog'

async function loadWorkspaceData() {
  return Promise.allSettled([getApiHealth(), listDatasets(), listModels()])
}

function Icon({
  name,
  size = 18,
}: {
  name: 'activity' | 'arrow' | 'book' | 'database' | 'grid' | 'layers' | 'refresh' | 'upload'
  size?: number
}) {
  const paths: Record<typeof name, string> = {
    activity: 'M3 12h4l3-8 4 16 3-8h4',
    arrow: 'M7 17 17 7M7 7h10v10',
    book: 'M4 5.5A2.5 2.5 0 0 1 6.5 3H20v17H6.5A2.5 2.5 0 0 1 4 17.5v-12ZM4 17.5A2.5 2.5 0 0 1 6.5 15H20M8 7h8M8 10h8',
    database: 'M12 5c4.4 0 8 1.3 8 3s-3.6 3-8 3-8-1.3-8-3 3.6-3 8-3Zm-8 3v8c0 1.7 3.6 3 8 3s8-1.3 8-3V8M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3',
    grid: 'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z',
    layers: 'm12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5',
    refresh: 'M20 7v5h-5M4 17v-5h5m-4-3a7 7 0 0 1 12-3l3 3M4 12l3 3a7 7 0 0 0 12-3',
    upload: 'M12 16V4m0 0L7 9m5-5 5 5M4 16v4h16v-4',
  }

  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name]} />
    </svg>
  )
}

function formatNumber(value: number | null | undefined) {
  return value == null ? '—' : new Intl.NumberFormat().format(value)
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function formatDate(value: string) {
  return new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  }).format(new Date(value))
}

function metricFor(model: Model) {
  const key = model.problem_type === 'classification' ? 'accuracy' : 'r2'
  const value = model.metrics[key]
  return {
    label: model.problem_type === 'classification' ? 'Accuracy' : 'R² score',
    value:
      typeof value === 'number'
        ? model.problem_type === 'classification'
          ? `${(value * 100).toFixed(1)}%`
          : value.toFixed(3)
        : '—',
  }
}

function isIdentifierColumn(columnName: string) {
  const name = columnName.toLowerCase().trim().replace(/\s+/g, '_')
  return (
    new Set(['id', 'customer_id', 'user_id', 'phone', 'mobile', 'zip', 'postal']).has(name) ||
    name.endsWith('_id') ||
    name.endsWith('id')
  )
}

function getTrainingTargets(analysis: AnalysisResult | null) {
  return (analysis?.column_profiles ?? []).filter(
    (profile) => !profile.is_constant && !isIdentifierColumn(profile.column_name),
  )
}

function suggestedProblemType(
  profile: ColumnProfile,
): TrainingRequest['problem_type'] {
  const categoricalType = /^(object|category|string|bool)/i.test(profile.data_type)
  return categoricalType || profile.unique_values <= 20
    ? 'classification'
    : 'regression'
}

function App() {
  const [view, setView] = useState<View>('overview')
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [models, setModels] = useState<Model[]>([])
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [loadError, setLoadError] = useState('')
  const [refreshing, setRefreshing] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [activeDataset, setActiveDataset] = useState<Dataset | null>(null)
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null)
  const [analyzingId, setAnalyzingId] = useState<string | null>(null)
  const [isTrainingOpen, setIsTrainingOpen] = useState(false)
  const [training, setTraining] = useState(false)
  const [targetColumn, setTargetColumn] = useState('')
  const [problemType, setProblemType] =
    useState<TrainingRequest['problem_type']>('classification')
  const [notice, setNotice] = useState('')
  const [todayLabel] = useState(() =>
    new Intl.DateTimeFormat(undefined, {
      weekday: 'short',
      month: 'short',
      day: 'numeric',
    }).format(new Date()),
  )
  const fileInput = useRef<HTMLInputElement>(null)

  function applyWorkspaceData(
    results: Awaited<ReturnType<typeof loadWorkspaceData>>,
  ) {
    const [healthResult, datasetResult, modelResult] = results
    setLoadError('')
    setApiOnline(healthResult.status === 'fulfilled')
    if (datasetResult.status === 'fulfilled') {
      setDatasets(datasetResult.value.items)
    }
    if (modelResult.status === 'fulfilled') {
      setModels(modelResult.value.items)
    }

    const errors = [datasetResult, modelResult]
      .filter(
        (result): result is PromiseRejectedResult =>
          result.status === 'rejected',
      )
      .map((result) =>
        result.reason instanceof Error
          ? result.reason.message
          : 'Unable to load workspace data.',
      )
    setLoadError(errors.join(' '))
    setRefreshing(false)
  }

  async function refreshWorkspace() {
    setRefreshing(true)
    setLoadError('')
    applyWorkspaceData(await loadWorkspaceData())
  }

  useEffect(() => {
    let active = true
    void loadWorkspaceData().then((results) => {
      if (active) applyWorkspaceData(results)
    })
    return () => {
      active = false
    }
  }, [])

  function showNotice(message: string) {
    setNotice(message)
    window.setTimeout(() => setNotice(''), 3500)
  }

  async function handleUpload(file?: File) {
    if (!file) return
    setUploading(true)
    setLoadError('')
    try {
      const dataset = await uploadDataset(file)
      await refreshWorkspace()
      setView('datasets')
      showNotice(`${dataset.filename} uploaded successfully.`)
    } catch (error) {
      setLoadError(
        error instanceof Error ? error.message : 'Dataset upload failed.',
      )
    } finally {
      setUploading(false)
      if (fileInput.current) fileInput.current.value = ''
    }
  }

  async function handleAnalyze(dataset: Dataset) {
    setActiveDataset(dataset)
    setAnalysis(null)
    setAnalyzingId(dataset.id)
    setLoadError('')
    try {
      const result = await analyzeDataset(dataset.id)
      setAnalysis(result)
    } catch (error) {
      setLoadError(
        error instanceof Error ? error.message : 'Dataset analysis failed.',
      )
    } finally {
      setAnalyzingId(null)
    }
  }

  function openTraining() {
    const candidates = getTrainingTargets(analysis)
    const target =
      candidates.find((profile) =>
        /target|label|outcome|churn|class|result/i.test(profile.column_name),
      ) ?? candidates.at(-1)
    setTargetColumn(target?.column_name ?? '')
    if (target) setProblemType(suggestedProblemType(target))
    setIsTrainingOpen(true)
  }

  async function handleTrain(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!activeDataset || !targetColumn) return
    setTraining(true)
    setLoadError('')
    try {
      const result = await trainModel(activeDataset.id, {
        target_column: targetColumn,
        problem_type: problemType,
        tune_threshold: false,
      })
      setIsTrainingOpen(false)
      await refreshWorkspace()
      setView('models')
      showNotice(
        `${result.model_name} ${result.model_version} trained and registered.`,
      )
    } catch (error) {
      setLoadError(
        error instanceof Error ? error.message : 'Model training failed.',
      )
    } finally {
      setTraining(false)
    }
  }

  const totalRows = datasets.reduce(
    (total, dataset) => total + (dataset.row_count ?? 0),
    0,
  )
  const issueCount = analysis?.total_quality_issues
  const trainingTargets = getTrainingTargets(analysis)
  const pageTitle =
    view === 'overview'
      ? 'Workspace overview'
      : view === 'datasets'
        ? 'Your datasets'
        : view === 'models'
          ? 'Model registry'
          : 'Application catalog'

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" onClick={() => setView('overview')}>
          <span className="brand-mark">
            <Icon name="activity" size={22} />
          </span>
          <span>
            <strong>DataPulse</strong>
            <small>INTELLIGENCE PLATFORM</small>
          </span>
        </a>

        <div className="nav-caption">WORKSPACE</div>
        <nav className="primary-nav" aria-label="Main navigation">
          <button
            className={view === 'overview' ? 'nav-item active' : 'nav-item'}
            onClick={() => setView('overview')}
          >
            <Icon name="grid" />
            <span>Overview</span>
          </button>
          <button
            className={view === 'datasets' ? 'nav-item active' : 'nav-item'}
            onClick={() => setView('datasets')}
          >
            <Icon name="database" />
            <span>Datasets</span>
            <span className="nav-count">{datasets.length}</span>
          </button>
          <button
            className={view === 'models' ? 'nav-item active' : 'nav-item'}
            onClick={() => setView('models')}
          >
            <Icon name="layers" />
            <span>Model registry</span>
            <span className="nav-count">{models.length}</span>
          </button>
          <button
            className={view === 'catalog' ? 'nav-item active' : 'nav-item'}
            onClick={() => setView('catalog')}
          >
            <Icon name="book" />
            <span>Product catalog</span>
          </button>
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-tip">
            <span className="tip-icon"><Icon name="activity" size={17} /></span>
            <strong>Your data, in focus</strong>
            <p>Profile, validate, and build models from one workspace.</p>
          </div>
          <div className="user-chip">
            <span className="user-avatar">DP</span>
            <span className="user-info">
              <strong>Data workspace</strong>
              <small>Local environment</small>
            </span>
            <span className="user-menu">•••</span>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumbs">
            <span>Workspace</span>
            <span className="crumb-separator">/</span>
            <strong>{pageTitle}</strong>
          </div>
          <div className="topbar-actions">
            <span className={`connection ${apiOnline ? 'online' : apiOnline === false ? 'offline' : ''}`}>
              <span className="connection-dot" />
              {apiOnline ? 'API connected' : apiOnline === false ? 'API unavailable' : 'Checking API'}
            </span>
            <button
              className="icon-button"
              type="button"
              onClick={() => void refreshWorkspace()}
              aria-label="Refresh workspace"
              title="Refresh workspace"
            >
              <Icon name="refresh" />
            </button>
            <button
              className="button button-primary top-upload"
              type="button"
              onClick={() => fileInput.current?.click()}
              disabled={uploading}
            >
              <Icon name="upload" size={16} />
              {uploading ? 'Uploading…' : 'Upload dataset'}
            </button>
            <input
              ref={fileInput}
              className="visually-hidden"
              type="file"
              accept=".csv,.xlsx"
              onChange={(event) => void handleUpload(event.target.files?.[0])}
            />
          </div>
        </header>

        <div className="page-content">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><span className="eyebrow-line" /> DATA OPERATIONS</div>
              <h1>{pageTitle}</h1>
              <p>
                {view === 'overview'
                  ? 'A clear view of your data assets, quality, and machine learning.'
                  : view === 'datasets'
                    ? 'Upload, inspect, and analyze the data behind your work.'
                    : view === 'models'
                      ? 'Explore trained models and their evaluation performance.'
                      : 'What DataPulse does, how to use it, and where it fits.'}
              </p>
            </div>
            <div className="heading-date">
              <span className="date-label">TODAY</span>
              <strong>{todayLabel}</strong>
            </div>
          </section>

          {apiOnline === false && (
            <div className="alert alert-warning">
              <span className="alert-indicator" />
              <div>
                <strong>Backend API is not responding.</strong>
                <p>
                  Start the FastAPI server on port 8000, then refresh this
                  workspace.
                </p>
              </div>
            </div>
          )}
          {loadError && (
            <div className="alert alert-error" role="alert">
              <div>
                <strong>Something needs attention</strong>
                <p>{loadError}</p>
              </div>
              <button
                type="button"
                className="alert-close"
                onClick={() => setLoadError('')}
                aria-label="Dismiss error"
              >
                ×
              </button>
            </div>
          )}

          {view !== 'catalog' && <section className="stat-grid" aria-label="Workspace statistics">
            <StatCard
              label="Total datasets"
              value={formatNumber(datasets.length)}
              detail="In your workspace"
              icon="database"
              tone="violet"
              loading={refreshing && datasets.length === 0}
            />
            <StatCard
              label="Records available"
              value={formatNumber(totalRows)}
              detail="Across all datasets"
              icon="grid"
              tone="blue"
              loading={refreshing && datasets.length === 0}
            />
            <StatCard
              label="Quality flags"
              value={issueCount == null ? '—' : formatNumber(issueCount)}
              detail={issueCount == null ? 'Run an analysis to see issues' : 'From the latest scan'}
              icon="activity"
              tone={issueCount ? 'amber' : 'green'}
            />
            <StatCard
              label="Registered models"
              value={formatNumber(models.length)}
              detail="Available in model registry"
              icon="layers"
              tone="teal"
              loading={refreshing && models.length === 0}
            />
          </section>}

          {view === 'overview' && (
            <Overview
              datasets={datasets}
              models={models}
              analyzingId={analyzingId}
              onAnalyze={(dataset) => void handleAnalyze(dataset)}
              onViewDatasets={() => setView('datasets')}
              onViewModels={() => setView('models')}
              onUpload={() => fileInput.current?.click()}
              uploadDisabled={uploading}
            />
          )}

          {view === 'datasets' && (
            <DatasetWorkspace
              datasets={datasets}
              activeDataset={activeDataset}
              analysis={analysis}
              analyzingId={analyzingId}
              onAnalyze={(dataset) => void handleAnalyze(dataset)}
              onTrain={openTraining}
              onUpload={() => fileInput.current?.click()}
              uploadDisabled={uploading}
            />
          )}

          {view === 'models' && <ModelRegistry models={models} />}

          {view === 'catalog' && (
            <CatalogPage
              onUpload={() => fileInput.current?.click()}
              onOpenDatasets={() => setView('datasets')}
              onOpenModels={() => setView('models')}
            />
          )}

          <footer className="page-footer">
            <span>DataPulse <span className="footer-dot">•</span> Data intelligence, made clear.</span>
            <span>API {apiOnline ? 'online' : apiOnline === false ? 'offline' : 'checking'}</span>
          </footer>
        </div>
      </main>

      {notice && <div className="toast" role="status">{notice}</div>}

      {isTrainingOpen && activeDataset && (
        <div className="modal-backdrop" onMouseDown={(event) => {
          if (event.target === event.currentTarget && !training) setIsTrainingOpen(false)
        }}>
          <section className="modal-card" role="dialog" aria-modal="true" aria-labelledby="train-title">
            <button
              type="button"
              className="modal-close"
              onClick={() => setIsTrainingOpen(false)}
              aria-label="Close dialog"
              disabled={training}
            >
              ×
            </button>
            <div className="modal-kicker"><Icon name="layers" size={16} /> MODEL TRAINING</div>
            <h2 id="train-title">Train a model</h2>
            <p className="modal-description">
              Choose the column to predict in <strong>{activeDataset.filename}</strong>.
            </p>
            <form className="training-form" onSubmit={(event) => void handleTrain(event)}>
              <label>
                Prediction target
                <select
                  required
                  value={targetColumn}
                  disabled={!trainingTargets.length || training}
                  onChange={(event) => {
                    const selected = trainingTargets.find(
                      (profile) => profile.column_name === event.target.value,
                    )
                    setTargetColumn(event.target.value)
                    if (selected) setProblemType(suggestedProblemType(selected))
                  }}
                >
                  {trainingTargets.map((profile) => (
                    <option key={profile.column_name} value={profile.column_name}>
                      {profile.column_name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Problem type
                <select
                  value={problemType}
                  onChange={(event) =>
                    setProblemType(event.target.value as TrainingRequest['problem_type'])
                  }
                >
                  <option value="classification">Classification</option>
                  <option value="regression">Regression</option>
                </select>
              </label>
              <div className="training-note">
                {trainingTargets.length
                  ? 'ID-like and constant fields are excluded. Check the suggested target and problem type before training.'
                  : 'No usable target columns were found. The dataset needs a non-constant, non-identifier column.'}
              </div>
              <div className="modal-actions">
                <button
                  className="button button-quiet"
                  type="button"
                  onClick={() => setIsTrainingOpen(false)}
                  disabled={training}
                >
                  Cancel
                </button>
                <button className="button button-primary" type="submit" disabled={training || !targetColumn || !trainingTargets.length}>
                  {training ? 'Training model…' : 'Start training'}
                  {!training && <Icon name="arrow" size={15} />}
                </button>
              </div>
            </form>
          </section>
        </div>
      )}
    </div>
  )
}

function StatCard({
  label,
  value,
  detail,
  icon,
  tone,
  loading = false,
}: {
  label: string
  value: string
  detail: string
  icon: 'activity' | 'database' | 'grid' | 'layers'
  tone: 'amber' | 'blue' | 'green' | 'teal' | 'violet'
  loading?: boolean
}) {
  return (
    <article className="stat-card">
      <div className="stat-top">
        <span className="stat-label">{label}</span>
        <span className={`stat-icon ${tone}`}><Icon name={icon} size={18} /></span>
      </div>
      <strong className="stat-value">{loading ? <span className="skeleton-value" /> : value}</strong>
      <span className="stat-detail">{detail}</span>
    </article>
  )
}

function Overview({
  datasets,
  models,
  analyzingId,
  onAnalyze,
  onViewDatasets,
  onViewModels,
  onUpload,
  uploadDisabled,
}: {
  datasets: Dataset[]
  models: Model[]
  analyzingId: string | null
  onAnalyze: (dataset: Dataset) => void
  onViewDatasets: () => void
  onViewModels: () => void
  onUpload: () => void
  uploadDisabled: boolean
}) {
  return (
    <>
      <section className="overview-grid">
        <article className="panel dataset-panel">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">DATA LIBRARY</span>
              <h2>Recent datasets</h2>
            </div>
            <button className="text-button" type="button" onClick={onViewDatasets}>
              View all <Icon name="arrow" size={14} />
            </button>
          </div>
          {datasets.length ? (
            <DatasetTable
              datasets={datasets.slice(0, 5)}
              analyzingId={analyzingId}
              onAnalyze={onAnalyze}
            />
          ) : (
            <EmptyState
              icon="database"
              title="Your data workspace is ready"
              description="Upload a CSV or Excel file to start profiling and improving your data."
              action="Upload your first dataset"
              onAction={onUpload}
              disabled={uploadDisabled}
            />
          )}
        </article>

        <article className="panel model-panel">
          <div className="panel-heading">
            <div>
              <span className="section-kicker">MACHINE LEARNING</span>
              <h2>Recent models</h2>
            </div>
            <button className="text-button" type="button" onClick={onViewModels}>
              Registry <Icon name="arrow" size={14} />
            </button>
          </div>
          {models.length ? (
            <div className="model-list">
              {models.slice(0, 4).map((model) => (
                <ModelListItem key={model.id} model={model} />
              ))}
            </div>
          ) : (
            <EmptyState
              icon="layers"
              title="No models yet"
              description="Analyze a dataset, then train a model to see results here."
              compact
            />
          )}
        </article>
      </section>
      <section className="workflow-strip">
        <div className="workflow-icon"><Icon name="activity" size={20} /></div>
        <div>
          <span className="section-kicker">YOUR WORKFLOW</span>
          <strong>From raw data to useful insight</strong>
          <p>Upload a dataset, run a quality analysis, and train models against the columns that matter.</p>
        </div>
        <div className="workflow-steps">
          <span><b>01</b> Upload</span>
          <i />
          <span><b>02</b> Analyze</span>
          <i />
          <span><b>03</b> Model</span>
        </div>
      </section>
    </>
  )
}

function DatasetWorkspace({
  datasets,
  activeDataset,
  analysis,
  analyzingId,
  onAnalyze,
  onTrain,
  onUpload,
  uploadDisabled,
}: {
  datasets: Dataset[]
  activeDataset: Dataset | null
  analysis: AnalysisResult | null
  analyzingId: string | null
  onAnalyze: (dataset: Dataset) => void
  onTrain: () => void
  onUpload: () => void
  uploadDisabled: boolean
}) {
  return (
    <section className="panel workspace-panel">
      <div className="panel-heading">
        <div>
          <span className="section-kicker">DATA LIBRARY</span>
          <h2>All datasets <span className="heading-count">{datasets.length}</span></h2>
        </div>
        <button className="button button-secondary" type="button" onClick={onUpload} disabled={uploadDisabled}>
          <Icon name="upload" size={15} /> Upload dataset
        </button>
      </div>
      {datasets.length ? (
        <DatasetTable
          datasets={datasets}
          analyzingId={analyzingId}
          onAnalyze={onAnalyze}
        />
      ) : (
        <EmptyState
          icon="database"
          title="No datasets to show"
          description="Add a CSV or XLSX file. DataPulse will store it in your workspace for analysis."
          action="Choose a file"
          onAction={onUpload}
          disabled={uploadDisabled}
        />
      )}
      {activeDataset && analysis && (
        <AnalysisPanel
          dataset={activeDataset}
          analysis={analysis}
          onTrain={onTrain}
        />
      )}
    </section>
  )
}

function DatasetTable({
  datasets,
  analyzingId,
  onAnalyze,
}: {
  datasets: Dataset[]
  analyzingId: string | null
  onAnalyze: (dataset: Dataset) => void
}) {
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            <th>Dataset name</th>
            <th>Records</th>
            <th>Columns</th>
            <th>File size</th>
            <th>Added</th>
            <th><span className="visually-hidden">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          {datasets.map((dataset) => (
            <tr key={dataset.id}>
              <td>
                <div className="file-cell">
                  <span className="file-icon"><Icon name="database" size={17} /></span>
                  <span className="file-name">
                    <strong title={dataset.filename}>{dataset.filename}</strong>
                    <small>{dataset.file_format.toUpperCase()} · {dataset.status}</small>
                  </span>
                </div>
              </td>
              <td className="numeric-cell">{formatNumber(dataset.row_count)}</td>
              <td className="numeric-cell">{formatNumber(dataset.column_count)}</td>
              <td className="muted-cell">{formatBytes(dataset.file_size_bytes)}</td>
              <td className="muted-cell">{formatDate(dataset.created_at)}</td>
              <td className="action-cell">
                <button
                  type="button"
                  className="table-action"
                  onClick={() => onAnalyze(dataset)}
                  disabled={analyzingId === dataset.id}
                >
                  {analyzingId === dataset.id ? 'Analyzing…' : 'Analyze'}
                  {analyzingId !== dataset.id && <Icon name="arrow" size={13} />}
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function AnalysisPanel({
  dataset,
  analysis,
  onTrain,
}: {
  dataset: Dataset
  analysis: AnalysisResult
  onTrain: () => void
}) {
  const summary = analysis.dataset_summary
  return (
    <section className="analysis-section">
      <div className="analysis-heading">
        <div>
          <span className="section-kicker">LATEST ANALYSIS</span>
          <h2>{dataset.filename}</h2>
          <p>Completed in {analysis.duration_ms ?? 0} ms · {analysis.status}</p>
        </div>
        <button type="button" className="button button-primary" onClick={onTrain}>
          <Icon name="layers" size={16} /> Train a model
        </button>
      </div>
      <div className="analysis-metrics">
        <div><span>Rows scanned</span><strong>{formatNumber(summary.total_rows)}</strong></div>
        <div><span>Columns profiled</span><strong>{formatNumber(summary.total_columns)}</strong></div>
        <div><span>Duplicate rows</span><strong>{formatNumber(summary.duplicate_rows)}</strong></div>
        <div><span>Quality findings</span><strong className={analysis.total_quality_issues ? 'text-amber' : 'text-green'}>{formatNumber(analysis.total_quality_issues)}</strong></div>
      </div>
      <div className="analysis-columns">
        <div className="analysis-block">
          <div className="subheading">
            <h3>Column profile</h3>
            <span>{analysis.column_profiles.length} fields</span>
          </div>
          <div className="profile-table-wrap">
            <table className="profile-table">
              <thead>
                <tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th></tr>
              </thead>
              <tbody>
                {analysis.column_profiles.map((profile) => (
                  <tr key={profile.column_name}>
                    <td>{profile.column_name}</td>
                    <td><span className="type-pill">{profile.data_type}</span></td>
                    <td>
                      <span className={profile.missing_values ? 'missing-value' : ''}>
                        {formatNumber(profile.missing_values)}
                        {profile.missing_percentage ? ` (${profile.missing_percentage}%)` : ''}
                      </span>
                    </td>
                    <td>{formatNumber(profile.unique_values)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="analysis-block issues-block">
          <div className="subheading">
            <h3>Quality findings</h3>
            <span>{analysis.quality_issues.length} found</span>
          </div>
          {analysis.quality_issues.length ? (
            <ul className="issue-list">
              {analysis.quality_issues.slice(0, 6).map((issue, index) => (
                <li key={`${issue.issue}-${issue.column_name ?? 'dataset'}-${index}`}>
                  <span className={`severity-dot ${issue.severity}`} />
                  <span className="issue-description">
                    <strong>{issue.issue}</strong>
                    <small>{issue.column_name ?? 'Entire dataset'}</small>
                  </span>
                  <span className="issue-count">{formatNumber(issue.count)}</span>
                </li>
              ))}
            </ul>
          ) : (
            <div className="no-issues">
              <span className="success-check">✓</span>
              <div><strong>Looking good</strong><small>No quality issues were found.</small></div>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

function ModelListItem({ model }: { model: Model }) {
  const metric = metricFor(model)
  return (
    <div className="model-list-item">
      <span className={`model-type-icon ${model.problem_type}`}>
        <Icon name={model.problem_type === 'classification' ? 'grid' : 'activity'} size={17} />
      </span>
      <span className="model-list-info">
        <strong>{model.model_name}</strong>
        <small>{model.problem_type} · v{model.model_version} · {model.target_column}</small>
      </span>
      <span className="model-score">
        <strong>{metric.value}</strong>
        <small>{metric.label}</small>
      </span>
    </div>
  )
}

function ModelRegistry({ models }: { models: Model[] }) {
  return (
    <section className="panel workspace-panel">
      <div className="panel-heading">
        <div>
          <span className="section-kicker">MACHINE LEARNING</span>
          <h2>Registered models <span className="heading-count">{models.length}</span></h2>
        </div>
      </div>
      {models.length ? (
        <div className="table-scroll">
          <table className="data-table model-table">
            <thead>
              <tr><th>Model</th><th>Problem</th><th>Target</th><th>Performance</th><th>Status</th><th>Trained</th></tr>
            </thead>
            <tbody>
              {models.map((model) => {
                const metric = metricFor(model)
                return (
                  <tr key={model.id}>
                    <td>
                      <div className="file-cell">
                        <span className={`model-type-icon ${model.problem_type}`}>
                          <Icon name={model.problem_type === 'classification' ? 'grid' : 'activity'} size={16} />
                        </span>
                        <span className="file-name">
                          <strong>{model.model_name}</strong>
                          <small>Version {model.model_version}</small>
                        </span>
                      </div>
                    </td>
                    <td><span className="type-pill">{model.problem_type}</span></td>
                    <td>{model.target_column}</td>
                    <td><strong className="performance-value">{metric.value}</strong><small className="performance-label">{metric.label}</small></td>
                    <td><span className={`status-pill ${model.status.toLowerCase()}`}>{model.status}</span></td>
                    <td className="muted-cell">{formatDate(model.trained_at ?? model.created_at)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <EmptyState
          icon="layers"
          title="Your model registry is empty"
          description="Analyze a dataset and train a model to register it here."
        />
      )}
    </section>
  )
}

function EmptyState({
  icon,
  title,
  description,
  action,
  onAction,
  disabled = false,
  compact = false,
}: {
  icon: 'database' | 'layers'
  title: string
  description: string
  action?: string
  onAction?: () => void
  disabled?: boolean
  compact?: boolean
}) {
  return (
    <div className={`empty-state ${compact ? 'compact' : ''}`}>
      <span className="empty-icon"><Icon name={icon} size={22} /></span>
      <strong>{title}</strong>
      <p>{description}</p>
      {action && onAction && (
        <button type="button" className="button button-secondary" onClick={onAction} disabled={disabled}>
          <Icon name="upload" size={15} /> {action}
        </button>
      )}
    </div>
  )
}

export default App
