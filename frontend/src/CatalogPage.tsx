import './CatalogPage.css'

interface CatalogPageProps {
  onUpload: () => void
  onOpenDatasets: () => void
  onOpenModels: () => void
}

function CatalogPage({
  onUpload,
  onOpenDatasets,
  onOpenModels,
}: CatalogPageProps) {
  return (
    <div className="catalog-page">
      <section className="catalog-hero">
        <div className="catalog-hero-copy">
          <span className="catalog-overline">
            <span className="catalog-overline-mark" />
            THE DATAPULSE CATALOG
          </span>
          <h2>Make your data easier to trust and act on.</h2>
          <p>
            DataPulse is a data intelligence workspace for exploring dataset
            quality, training predictive models, and keeping track of model
            results - from one place.
          </p>
          <div className="catalog-hero-actions">
            <button type="button" className="catalog-primary-action" onClick={onUpload}>
              Upload a dataset <span aria-hidden="true">↗</span>
            </button>
            <button type="button" className="catalog-secondary-action" onClick={onOpenDatasets}>
              Explore workspace
            </button>
          </div>
          <div className="catalog-format-line">
            <span className="format-check">✓</span> CSV and XLSX files
            <span className="format-divider" />
            <span className="format-check">✓</span> Classification and regression
          </div>
        </div>
        <div className="catalog-hero-visual" aria-hidden="true">
          <div className="visual-orbit orbit-one" />
          <div className="visual-orbit orbit-two" />
          <div className="visual-glow" />
          <div className="visual-window">
            <div className="visual-window-top">
              <span><i /><i /><i /></span>
              <small>DATA QUALITY OVERVIEW</small>
              <b>•••</b>
            </div>
            <div className="visual-window-body">
              <div className="visual-summary">
                <span>
                  <small>ROWS SCANNED</small>
                  <strong>12,480</strong>
                </span>
                <span className="visual-health">
                  <i /> PROFILED
                </span>
              </div>
              <div className="visual-chart">
                <div className="chart-labels"><span>Records</span><span>Quality score</span></div>
                <div className="chart-bars">
                  <i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i />
                </div>
                <div className="chart-baseline" />
              </div>
              <div className="visual-findings">
                <span className="finding-dot" />
                <span><b>Missing values</b><small>Review recommended</small></span>
                <strong>12</strong>
              </div>
            </div>
          </div>
          <span className="visual-tag tag-profile">01 / PROFILE</span>
          <span className="visual-tag tag-model">02 / MODEL</span>
          <span className="visual-spark spark-one">✳</span>
          <span className="visual-spark spark-two">✳</span>
        </div>
      </section>

      <section className="catalog-section">
        <div className="catalog-section-heading">
          <div>
            <span className="catalog-section-label">CAPABILITIES</span>
            <h2>One workspace. Three useful layers.</h2>
          </div>
          <p>
            Start with the data you have. Build toward better questions and
            measurable outcomes.
          </p>
        </div>
        <div className="capability-grid">
          <article className="capability-card">
            <span className="capability-number">01</span>
            <span className="capability-symbol symbol-violet">◫</span>
            <h3>Understand your data</h3>
            <p>
              Profile rows and columns, data types, missing values, distinct
              values, numeric ranges, and duplicate records.
            </p>
            <div className="capability-tags">
              <span>Column profiles</span><span>Dataset summary</span>
            </div>
          </article>
          <article className="capability-card">
            <span className="capability-number">02</span>
            <span className="capability-symbol symbol-amber">⌁</span>
            <h3>Spot data quality issues</h3>
            <p>
              Surface missing data, duplicate rows, invalid email formats,
              out-of-range ages, negative monetary values, and constant or
              empty columns.
            </p>
            <div className="capability-tags">
              <span>Severity signals</span><span>Recommendations</span>
            </div>
          </article>
          <article className="capability-card">
            <span className="capability-number">03</span>
            <span className="capability-symbol symbol-teal">⌘</span>
            <h3>Build and evaluate models</h3>
            <p>
              Train classification or regression candidates, compare evaluation
              metrics, and keep trained versions in a model registry.
            </p>
            <div className="capability-tags">
              <span>Cross-validation</span><span>Versioned registry</span>
            </div>
          </article>
        </div>
      </section>

      <section className="catalog-how-section">
        <div className="how-intro">
          <span className="catalog-section-label">HOW TO USE IT</span>
          <h2>From file to informed next step.</h2>
          <p>
            The dashboard is designed around a short, repeatable workflow. Keep
            the prediction target and business question in mind as you go.
          </p>
          <button type="button" className="catalog-text-action" onClick={onOpenDatasets}>
            Go to your datasets <span aria-hidden="true">→</span>
          </button>
        </div>
        <ol className="how-steps">
          <li>
            <span className="how-step-index">01</span>
            <div><h3>Upload a dataset</h3><p>Choose a CSV or XLSX file. DataPulse stores the uploaded file on the backend and adds it to your dataset library.</p></div>
          </li>
          <li>
            <span className="how-step-index">02</span>
            <div><h3>Run an analysis</h3><p>Open the dataset and select Analyze to see its profile, quality findings, and dataset-level summary.</p></div>
          </li>
          <li>
            <span className="how-step-index">03</span>
            <div><h3>Train with a meaningful target</h3><p>Choose the outcome column - not a row identifier - then select classification for categories or regression for numeric values.</p></div>
          </li>
          <li>
            <span className="how-step-index">04</span>
            <div><h3>Review the model registry</h3><p>Compare registered model versions, their target, status, and holdout performance metrics.</p></div>
          </li>
        </ol>
      </section>

      <section className="catalog-usecases">
        <div className="catalog-section-heading usecases-heading">
          <div>
            <span className="catalog-section-label">WHERE IT FITS</span>
            <h2>Useful across data-rich teams.</h2>
          </div>
          <p>Example starting points - the right use depends on your data and validation needs.</p>
        </div>
        <div className="usecase-grid">
          <article className="usecase-card">
            <span className="usecase-index">A</span>
            <h3>Customer analytics</h3>
            <p>Profile customer tables and explore a validated churn or retention target.</p>
          </article>
          <article className="usecase-card">
            <span className="usecase-index">B</span>
            <h3>Data operations</h3>
            <p>Check recurring CSV/XLSX extracts for completeness, duplicates, and obvious quality issues.</p>
          </article>
          <article className="usecase-card">
            <span className="usecase-index">C</span>
            <h3>Planning and forecasting</h3>
            <p>Evaluate regression models for numeric outcomes such as demand, cost, or delivery time.</p>
          </article>
          <article className="usecase-card">
            <span className="usecase-index">D</span>
            <h3>Model review</h3>
            <p>Keep model versions and evaluation results visible; use monitoring APIs to inspect predictions and drift.</p>
          </article>
        </div>
      </section>

      <section className="catalog-api-section">
        <div className="api-section-copy">
          <span className="catalog-section-label">BEYOND THE DASHBOARD</span>
          <h2>More workflows are available through the backend API.</h2>
          <p>
            The current UI covers dataset upload, analysis, model training, and
            the registry. The FastAPI backend also exposes cleaning preview and
            export, prediction, prediction history, feedback metrics, and drift
            summaries.
          </p>
          <div className="api-workflow-list">
            <span><i>✓</i> Preview and export cleaning operations</span>
            <span><i>✓</i> Predict with registered models</span>
            <span><i>✓</i> Review prediction history and drift signals</span>
          </div>
          <p className="api-doc-hint">Explore the API at <code>/docs</code> on your backend server.</p>
        </div>
        <div className="api-section-side">
          <div className="api-side-icon">API</div>
          <strong>Designed to connect</strong>
          <p>React dashboard · FastAPI services · PostgreSQL metadata · Backend file and model storage</p>
          <button type="button" className="catalog-text-action" onClick={onOpenModels}>
            View model registry <span aria-hidden="true">→</span>
          </button>
        </div>
      </section>

      <section className="catalog-caution">
        <span className="caution-icon">i</span>
        <div>
          <strong>Use model results with context.</strong>
          <p>
            Holdout metrics estimate performance on a test split; they do not
            guarantee future outcomes. Drift is a distribution-change signal,
            not proof of performance loss. The current backend does not provide
            authentication or per-user data isolation, so do not expose it to
            untrusted networks or upload sensitive data without appropriate
            controls.
          </p>
        </div>
      </section>

      <section className="catalog-bottom-cta">
        <div>
          <span>READY TO EXPLORE?</span>
          <h2>Bring your first dataset into focus.</h2>
        </div>
        <button type="button" onClick={onUpload}>Upload a dataset <span aria-hidden="true">↗</span></button>
      </section>
    </div>
  )
}

export default CatalogPage
