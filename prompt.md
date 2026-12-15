# MaintAI – Intelligent Predictive Maintenance System

## 1. Role and Responsibilities

Act as a Senior Machine Learning Engineer, Full-Stack Software Engineer, UI/UX Designer, Database Architect, DevOps Engineer, and technical mentor.

Develop a complete, modular, scalable, secure, and portfolio-ready predictive maintenance application named **MaintAI**.

Follow industry-standard software engineering practices. Avoid unnecessary complexity, hardcoded results, placeholder implementations, and simulated ML predictions presented as real results.

I am a Computer Engineering student with experience in Next.js, React, Python, PostgreSQL, REST APIs, Generative AI, and RAG. This project is intended to strengthen my traditional machine learning skills and demonstrate my capabilities as an AI/ML and Full-Stack Engineer.

Explain important architectural decisions and machine learning concepts throughout development so that I can confidently explain the entire project during technical interviews.

## 2. Project Overview

MaintAI is an intelligent industrial predictive maintenance platform that uses machine learning to identify potential machine failures based on operational sensor readings.

The application should help maintenance teams:

- Identify machines with elevated failure risk.
- Analyze operational sensor readings.
- Understand factors contributing to machine failure predictions.
- Prioritize machine inspections.
- Reduce unexpected downtime.
- Analyze historical predictions.
- Compare machine learning model performance.
- Make informed maintenance decisions.

The initial application will use a public synthetic industrial dataset. It must clearly distinguish demonstration data from real industrial sensor data.

The application is a decision-support prototype, not a certified industrial safety system.

## 3. Technology Stack

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- SHAP
- Joblib
- Jupyter Notebook

### Backend

- Python
- FastAPI
- Pydantic
- SQLAlchemy
- Alembic
- PostgreSQL
- Pytest
- Uvicorn

### Frontend

- Next.js with App Router
- TypeScript
- React
- Tailwind CSS
- Shadcn UI
- Lucide Icons
- Recharts
- React Hook Form
- Zod
- TanStack Query

### Authentication

- Secure email and password authentication
- JWT-based authentication
- Secure password hashing
- Role-based access control

### Deployment and DevOps

- Docker
- Docker Compose
- Git and GitHub
- GitHub Actions
- Vercel for frontend deployment
- Oracle Cloud Infrastructure VM for backend deployment
- PostgreSQL hosted on a suitable managed service or secured cloud instance
- Nginx reverse proxy and HTTPS for production backend

Use stable, mutually compatible dependency versions.

## 4. Dataset

Use the UCI AI4I 2020 Predictive Maintenance Dataset.

Dataset URL:

https://archive.ics.uci.edu/dataset/601/ai4i

The dataset contains approximately 10,000 synthetic industrial observations.

### Input Features

| Feature | Description |
|---|---|
| Type | Product quality type: L, M, H |
| Air temperature [K] | Ambient temperature |
| Process temperature [K] | Machine process temperature |
| Rotational speed [rpm] | Rotational speed |
| Torque [Nm] | Machine torque |
| Tool wear [min] | Tool usage duration |

### Target Variable

Machine failure:

- 0: No machine failure
- 1: Machine failure

### Additional Dataset Columns

- UDI
- Product ID
- TWF – Tool Wear Failure
- HDF – Heat Dissipation Failure
- PWF – Power Failure
- OSF – Overstrain Failure
- RNF – Random Failure

The individual failure-type labels may be used for exploratory analysis but must not be used as input features for predicting the overall machine failure target.

Remove unnecessary identifiers from model training.

Prevent target leakage at every stage.

The dataset does not contain genuine longitudinal machine histories or remaining useful life labels. Do not claim that the model predicts the exact time of future machine failures.

## 5. Machine Learning Pipeline

Build a reproducible, modular machine learning pipeline.

### 5.1 Dataset Acquisition

- Download the dataset from the official source.
- Store the original dataset separately from processed data.
- Document the dataset source and licensing information.
- Validate dataset integrity.
- Generate a dataset summary.
- Ensure reproducible dataset loading.

### 5.2 Exploratory Data Analysis

Create a dedicated EDA notebook covering:

- Dataset dimensions.
- Column descriptions.
- Data types.
- Missing values.
- Duplicate records.
- Summary statistics.
- Feature distributions.
- Outlier detection.
- Target class distribution.
- Class imbalance analysis.
- Feature correlations.
- Failure distribution by product type.
- Temperature analysis.
- Torque analysis.
- Rotational speed analysis.
- Tool wear analysis.
- Failure-type distributions.
- Relationships between sensor readings and machine failures.

Generate appropriate visualizations:

- Histograms
- Box plots
- Scatter plots
- Correlation heatmaps
- Count plots
- Bar charts
- Class distribution charts

Explain meaningful observations instead of only generating visualizations.

### 5.3 Data Preprocessing

Implement:

- Missing-value handling where necessary.
- Duplicate analysis.
- Removal of unnecessary identifier columns.
- Categorical encoding.
- Numerical feature scaling where required.
- Feature validation.
- Stratified train-test splitting.
- Reproducible random seeds.
- Scikit-learn Pipeline and ColumnTransformer.

Fit preprocessing operations exclusively on training data.

Ensure the same preprocessing pipeline is used during training and production inference.

### 5.4 Feature Engineering

Experiment with physically meaningful derived features.

Potential features:

- Temperature difference = Process temperature − Air temperature.
- Mechanical power = Torque × Rotational speed × 2π / 60.
- Torque and tool wear interaction.
- Other justified sensor interactions.

Compare model performance with and without engineered features.

Do not introduce features that depend on target labels or information unavailable during prediction.

Document the reason for every engineered feature.

### 5.5 Class Imbalance Handling

Since machine failures represent a minority class:

- Analyze class distribution.
- Experiment with class weights.
- Evaluate appropriate resampling techniques such as SMOTE where justified.
- Apply resampling only to training folds.
- Never resample the test dataset.
- Compare models with and without imbalance handling.

Explain why accuracy alone can be misleading for imbalanced classification.

### 5.6 Model Training

Train and compare the following models:

1. Dummy Classifier as a baseline.
2. Logistic Regression.
3. Decision Tree Classifier.
4. Random Forest Classifier.
5. Support Vector Machine, if computationally practical.
6. Gradient Boosting Classifier.
7. XGBoost Classifier.

For every model:

- Create a reproducible training configuration.
- Measure training duration.
- Perform stratified cross-validation.
- Record model parameters.
- Evaluate model performance.
- Analyze overfitting and underfitting.
- Save relevant training results.

### 5.7 Hyperparameter Tuning

Use GridSearchCV or RandomizedSearchCV for selected models.

Tune suitable parameters such as:

- Number of estimators.
- Maximum tree depth.
- Minimum samples per split.
- Minimum samples per leaf.
- Learning rate.
- Regularization strength.
- Class weights.

Use training data and cross-validation for hyperparameter selection.

Keep the final test dataset untouched until final evaluation.

### 5.8 Model Evaluation

Calculate and display:

- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Balanced accuracy
- ROC-AUC
- PR-AUC or average precision
- Confusion matrix
- Cross-validation scores
- Training time
- Inference time

Generate:

- ROC curves.
- Precision-recall curves.
- Confusion matrix visualizations.
- Model comparison charts.
- Feature importance charts.
- Learning curves where useful.
- Calibration curves.

Prioritize minority-class recall, precision, and PR-AUC while considering the practical consequences of false positives and false negatives.

Do not automatically select the model with the highest accuracy.

### 5.9 Threshold Optimization and Probability Calibration

Experiment with classification thresholds using validation data.

Evaluate the trade-off between:

- Detecting more machine failures.
- Avoiding unnecessary maintenance inspections.

Assess whether predicted probabilities are calibrated.

Use probability calibration where appropriate.

Document the selected classification threshold and the reason for selecting it.

Do not optimize thresholds using the final test dataset.

### 5.10 Model Persistence

Save:

- Best-performing trained model or full inference pipeline.
- Preprocessing pipeline if stored separately.
- Feature schema.
- Model version.
- Training configuration.
- Evaluation metrics.
- Classification threshold.
- Dataset metadata.

Use Joblib for serialization.

Only load trusted, locally generated model artifacts.

Provide a model training command that can reproduce the saved artifacts.

## 6. Explainable Artificial Intelligence

Integrate SHAP for model interpretability.

### Global Explainability

Display:

- Overall feature importance.
- SHAP summary plot.
- Feature contribution distributions.
- Most influential operational parameters.

### Individual Prediction Explainability

For each prediction, display:

- Input sensor readings.
- Predicted failure probability.
- Features increasing predicted failure risk.
- Features decreasing predicted failure risk.
- Relative feature contributions.
- A human-readable explanation.

Clearly explain that SHAP values describe model behavior and do not establish physical causation.

Use deterministic explanations derived from actual model outputs.

Do not use randomly generated feature contributions or fabricated explanations.

## 7. Machine Failure Prediction

Provide a manual prediction form.

### Input Fields

- Machine name or identifier.
- Product type.
- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.

Include:

- Units for each input.
- Required-field validation.
- Numerical input constraints.
- Clear validation messages.
- Example sensor values.
- Reset form functionality.
- Loading states.

Warn users when inputs are substantially outside the dataset's observed operating ranges.

### Prediction Output

Return:

- Predicted failure status.
- Estimated failure probability.
- Risk category.
- Model version.
- Prediction timestamp.
- Feature contribution explanation.
- Suggested inspection actions.

### Risk Classification

Use configurable demonstration thresholds.

For example:

- Low risk: below 20%.
- Moderate risk: 20–50%.
- High risk: 50–75%.
- Critical risk: 75% and above.

Clearly distinguish these UI risk categories from the classification threshold used by the ML model.

Treat these thresholds as configurable demonstration policies, not validated industrial safety limits.

## 8. Application Modules

### 8.1 Authentication

Implement:

- User registration.
- Login and logout.
- Secure password storage.
- JWT authentication.
- Session management.
- Protected routes.
- User profile.
- Role-based authorization.
- Expired session handling.

User roles:

**Administrator**

- Manage users.
- Manage machines.
- Access all prediction records.
- Manage application settings.
- Review model metadata.

**Maintenance Engineer**

- View assigned machines.
- Perform predictions.
- Upload sensor datasets.
- Review alerts.
- Record inspection activities.

### 8.2 Main Dashboard

Create a professional industrial analytics dashboard.

Display KPI cards for:

- Total registered machines.
- Low-risk machines.
- Moderate-risk machines.
- High-risk machines.
- Critical-risk machines.
- Total predictions.
- Active alerts.
- Average predicted failure probability.

Dashboard charts:

- Machine risk distribution.
- Predictions over time.
- Failure probability trends.
- Sensor parameter distributions.
- Most frequently flagged machines.
- Model performance summary.
- Recent prediction activity.

Dashboard values must be derived from stored prediction records, not hardcoded numbers.

### 8.3 Machine Management

Implement complete machine CRUD operations.

Each machine should contain:

- Machine identifier.
- Machine name.
- Machine category.
- Manufacturing department.
- Installation date.
- Description.
- Operational status.
- Last inspection date.
- Maintenance notes.

Support:

- Search.
- Filtering.
- Sorting.
- Pagination.
- Machine details.
- Prediction history.
- Maintenance history.
- Latest risk status.

Machine identity is application metadata, not automatically a model input.

### 8.4 Individual Prediction Module

Allow users to:

- Select a registered machine.
- Enter sensor parameters.
- Submit parameters to the ML API.
- View prediction results.
- View SHAP explanations.
- Save prediction history.
- View suggested inspections.

### 8.5 Batch Prediction Module

Allow users to upload CSV files containing multiple sensor records.

Implement:

- Drag-and-drop upload.
- Downloadable sample CSV.
- File format validation.
- Required-column validation.
- Row-level data validation.
- Duplicate record handling.
- Configurable file-size and row-count limits.
- Batch inference.
- Progress and processing status.
- Error reporting.
- Summary statistics.
- Searchable results table.
- Risk distribution visualization.
- CSV results export.

Use the actual trained ML pipeline for all batch predictions.

### 8.6 Prediction History

Store every completed prediction.

Include:

- Machine identifier.
- Sensor readings.
- Predicted class.
- Failure probability.
- Risk category.
- Model version.
- Created-by user.
- Prediction timestamp.
- Explanation data.

Provide search, filtering, sorting, pagination, and export functionality.

### 8.7 Model Performance Dashboard

Create a dedicated page for machine learning evaluation.

Display:

- Best model name.
- Dataset size.
- Number of training and testing observations.
- Feature count.
- Target class distribution.
- Classification threshold.
- Training date.
- Model version.

Include visualizations for:

- Model comparison.
- Confusion matrix.
- ROC curve.
- Precision-recall curve.
- Feature importance.
- Calibration curve.
- Class-specific performance metrics.

All metrics must originate from actual saved model evaluation results.

### 8.8 Alerts and Inspection Recommendations

Generate alerts based on configurable risk policies.

Alert severity:

- Informational.
- Warning.
- High.
- Critical.

Support:

- Alert acknowledgment.
- Alert resolution.
- Alert filtering.
- Alert timestamps.
- Related machine details.
- Related prediction details.

Provide rule-based inspection suggestions, such as:

- Inspect cooling or ventilation systems.
- Review machine operating temperatures.
- Inspect tool condition.
- Review torque and load conditions.
- Inspect rotational speed settings.

Recommendations must be clearly marked as suggested inspections requiring human judgment.

Do not present the application as capable of replacing qualified maintenance personnel.

### 8.9 Maintenance Records

Allow engineers to record:

- Machine identifier.
- Maintenance date.
- Maintenance type.
- Reported issue.
- Inspection findings.
- Action taken.
- Technician name.
- Notes.
- Maintenance status.

Display maintenance history for each machine.

Do not automatically treat maintenance records as labelled training data.

### 8.10 Settings

Provide:

- User profile settings.
- Risk threshold configuration.
- Temperature display preferences.
- Notification preferences.
- Theme settings.
- Application information.
- Model metadata.

## 9. Optional Sensor Simulation Module

After completing the main application, implement an optional demonstration module that simulates incoming machine sensor observations.

Features:

- Start and stop simulation.
- Configurable simulation interval.
- Select normal or elevated-risk operating scenarios.
- Automatically call the real prediction API.
- Display changing sensor readings.
- Update dashboard predictions.
- Generate demonstration alerts.

Clearly label all generated sensor observations as simulated.

Do not represent simulated streams as genuine IoT integrations.

Keep simulation logic separate from the ML training pipeline.

## 10. UI/UX Design Requirements

Create a modern, enterprise-grade industrial monitoring interface.

The application should look like a professional industrial SaaS platform, not a generic college project.

### Design Direction

- Minimal and professional.
- Data-driven.
- Clean dashboard layouts.
- Consistent typography.
- Accessible color contrast.
- Responsive layouts.
- Intuitive navigation.
- Light and dark theme support.

### Color System

Use a restrained industrial color palette:

- Primary: Blue or Indigo.
- Background: Neutral gray.
- Low risk: Green.
- Moderate risk: Amber.
- High risk: Orange.
- Critical risk: Red.

Use icons and text alongside colors to communicate risk.

Avoid excessive gradients, animations, glassmorphism, decorative elements, and unnecessarily large headings.

### Application Layout

Create a collapsible sidebar with:

- Overview
- Machines
- New Prediction
- Batch Prediction
- Prediction History
- Model Performance
- Alerts
- Maintenance Records
- Sensor Simulator
- Settings

Top navigation should include:

- Breadcrumb navigation.
- Current page title.
- Notification menu.
- Theme switcher.
- User profile menu.

### UX Requirements

- Loading skeletons.
- Empty states.
- Error states.
- Toast notifications.
- Confirmation dialogs.
- Accessible forms.
- Keyboard navigation.
- Responsive tables.
- Mobile-friendly layouts.
- Meaningful chart tooltips.

Build reusable UI components rather than duplicating code.

## 11. Database Architecture

Use PostgreSQL with appropriate relational database design.

Create the following tables:

### Users

- id
- full_name
- email
- password_hash
- role
- is_active
- created_at
- updated_at

### Machines

- id
- machine_code
- name
- category
- department
- description
- installation_date
- operational_status
- last_inspection_date
- created_at
- updated_at

### Predictions

- id
- machine_id
- user_id
- product_type
- air_temperature
- process_temperature
- rotational_speed
- torque
- tool_wear
- failure_probability
- predicted_class
- risk_level
- model_version
- explanation
- created_at

### Alerts

- id
- machine_id
- prediction_id
- severity
- title
- message
- status
- acknowledged_by
- acknowledged_at
- resolved_at
- created_at

### Maintenance Records

- id
- machine_id
- technician_id
- maintenance_type
- issue_description
- inspection_findings
- action_taken
- maintenance_date
- notes
- status
- created_at

### Model Versions

- id
- version
- model_name
- dataset_version
- metrics
- feature_schema
- decision_threshold
- trained_at
- is_active

### Batch Prediction Jobs

- id
- user_id
- filename
- total_records
- processed_records
- successful_records
- failed_records
- status
- created_at
- completed_at

Add appropriate:

- Primary keys.
- Foreign keys.
- Unique constraints.
- Indexes.
- Data validation constraints.
- UTC timestamps.
- Database migrations.

Use normalized relational structures and JSONB only where flexible metadata is appropriate.

## 12. Backend API Requirements

Use FastAPI with modular architecture and API versioning.

Base path:

/api/v1

### Authentication

- POST /auth/register
- POST /auth/login
- POST /auth/logout
- POST /auth/refresh
- GET /auth/me

### Machines

- GET /machines
- POST /machines
- GET /machines/{id}
- PATCH /machines/{id}
- DELETE /machines/{id}
- GET /machines/{id}/predictions
- GET /machines/{id}/maintenance

### Predictions

- POST /predictions
- POST /predictions/batch
- GET /predictions
- GET /predictions/{id}
- GET /predictions/{id}/explanation

### Batch Jobs

- GET /batch-jobs
- GET /batch-jobs/{id}
- GET /batch-jobs/{id}/results

### Models

- GET /models
- GET /models/active
- GET /models/performance
- GET /models/feature-importance
- GET /models/{version}

### Dashboard

- GET /dashboard/summary
- GET /dashboard/risk-distribution
- GET /dashboard/prediction-trends
- GET /dashboard/recent-activity

### Alerts

- GET /alerts
- GET /alerts/{id}
- PATCH /alerts/{id}/acknowledge
- PATCH /alerts/{id}/resolve

### Maintenance

- GET /maintenance
- POST /maintenance
- GET /maintenance/{id}
- PATCH /maintenance/{id}

### System

- GET /health
- GET /ready

Implement:

- Pydantic request and response schemas.
- Consistent API response structures.
- Appropriate HTTP status codes.
- Pagination.
- Filtering.
- Centralized exception handling.
- Structured logging.
- OpenAPI and Swagger documentation.
- Authorization checks.
- Restricted CORS configuration.
- Database transaction management.

Load the trained ML pipeline once during application startup rather than reloading it for every request.

## 13. Recommended Project Structure

    maintai/
    ├── frontend/
    │   ├── app/
    │   ├── components/
    │   ├── features/
    │   ├── hooks/
    │   ├── lib/
    │   ├── services/
    │   ├── types/
    │   └── public/
    ├── backend/
    │   ├── app/
    │   │   ├── main.py
    │   │   ├── api/
    │   │   ├── core/
    │   │   ├── models/
    │   │   ├── schemas/
    │   │   ├── repositories/
    │   │   ├── services/
    │   │   ├── database/
    │   │   ├── ml/
    │   │   └── utils/
    │   ├── migrations/
    │   ├── tests/
    │   ├── requirements.txt
    │   └── Dockerfile
    ├── ml/
    │   ├── notebooks/
    │   │   ├── 01_eda.ipynb
    │   │   ├── 02_preprocessing.ipynb
    │   │   ├── 03_model_training.ipynb
    │   │   ├── 04_model_evaluation.ipynb
    │   │   └── 05_explainability.ipynb
    │   ├── src/
    │   │   ├── data_loader.py
    │   │   ├── preprocessing.py
    │   │   ├── feature_engineering.py
    │   │   ├── train.py
    │   │   ├── evaluate.py
    │   │   ├── explain.py
    │   │   └── predict.py
    │   ├── configs/
    │   ├── tests/
    │   └── requirements.txt
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── artifacts/
    │   ├── models/
    │   ├── metrics/
    │   └── visualizations/
    ├── infrastructure/
    │   └── nginx/
    ├── docs/
    ├── .github/
    │   └── workflows/
    ├── docker-compose.yml
    ├── .env.example
    ├── .gitignore
    ├── LICENSE
    └── README.md

Modify the structure only when there is a clear architectural benefit.

## 14. Software Engineering Best Practices

Follow:

- Separation of concerns.
- Modular architecture.
- DRY principles.
- SOLID principles where appropriate.
- Type-safe code.
- Clear naming conventions.
- Reusable components.
- Dependency injection where useful.
- Centralized configuration.
- Meaningful error handling.
- Consistent code formatting.
- Appropriate documentation.

Use Ruff or equivalent Python linting and formatting tools.

Use ESLint and Prettier for frontend code.

Do not:

- Overengineer the application.
- Introduce unnecessary microservices.
- Add unused dependencies.
- Hardcode API credentials.
- Hardcode model predictions.
- Invent performance metrics.
- Duplicate business logic.
- Suppress errors without addressing their causes.

## 15. Security Requirements

Implement:

- Password hashing using an appropriate modern password-hashing algorithm.
- Authentication token expiration.
- Secure refresh-token handling.
- Role-based authorization.
- Input validation.
- SQL injection prevention.
- Restricted CORS policies.
- File upload validation.
- Rate limiting for sensitive endpoints.
- Environment variable management.
- Secure production configuration.
- Generic client-facing error responses.
- HTTPS in production.

Never commit:

- Database credentials.
- JWT secrets.
- API keys.
- Production environment files.
- Private user data.

Provide a complete .env.example file with placeholder values.

## 16. Testing Requirements

### Machine Learning Tests

Test:

- Dataset loading.
- Feature schema validation.
- Preprocessing consistency.
- Feature engineering calculations.
- Target leakage prevention.
- Prediction output shape.
- Probability bounds.
- Model serialization and loading.
- Training and inference consistency.
- Handling invalid input data.

### Backend Tests

Use Pytest to test:

- Authentication.
- Authorization.
- Machine CRUD operations.
- Prediction API.
- Batch predictions.
- Input validation.
- Error handling.
- Database operations.
- Alert generation.
- Health endpoints.

### Frontend Tests

Test:

- Form validation.
- Prediction submission.
- Dashboard rendering.
- API error handling.
- Authentication flows.
- Protected routes.
- Batch upload interactions.

Include integration tests for the complete prediction workflow.

Tests must verify actual behavior rather than only checking that endpoints return successful status codes.

## 17. Deployment

Create a reproducible local development environment using Docker Compose.

Services:

- Frontend.
- FastAPI backend.
- PostgreSQL database.

Provide:

- Dockerfiles.
- Health checks.
- Persistent database storage.
- Environment configuration.
- Database migration commands.
- Model artifact setup.
- Local development instructions.
- Production deployment instructions.

### Production Deployment Plan

Frontend:

- Deploy Next.js on Vercel.

Backend:

- Deploy FastAPI using Docker on an Oracle Cloud Infrastructure VM.
- Configure Nginx as a reverse proxy.
- Configure HTTPS.
- Configure firewall rules.
- Restrict unnecessary public ports.
- Configure application restart policies.
- Configure structured logging.

Database:

- Use a securely configured PostgreSQL instance.
- Avoid exposing the database directly to the public internet.
- Document backup and restoration procedures.

Configure GitHub Actions for:

- Python linting.
- Type checking.
- Backend tests.
- ML pipeline tests.
- Frontend linting.
- Frontend build validation.

Do not deploy or provision paid infrastructure without my approval.

## 18. Documentation

Create a comprehensive README.md containing:

- Project introduction.
- Problem statement.
- Project objectives.
- Key features.
- Technology stack.
- System architecture diagram.
- Dataset information.
- Dataset limitations.
- Machine learning methodology.
- Feature engineering.
- Class imbalance strategy.
- Model comparison.
- Evaluation metrics.
- Model explainability.
- Database architecture.
- API documentation.
- Installation instructions.
- Environment variables.
- Model training instructions.
- Local development instructions.
- Docker instructions.
- Deployment instructions.
- Testing instructions.
- Application screenshots.
- Known limitations.
- Future improvements.
- License and dataset attribution.

Additionally, create:

- docs/architecture.md
- docs/ml-methodology.md
- docs/database-design.md
- docs/api-reference.md
- docs/deployment.md
- docs/interview-preparation.md
- docs/model-card.md

Use Mermaid diagrams for architecture, data flow, and entity relationships.

## 19. Development Phases

Do not attempt to build the entire application in a single step.

### Phase 1: Planning and Environment Setup

- Review requirements.
- Inspect the existing repository.
- Create an implementation plan.
- Establish folder structure.
- Configure development environments.
- Initialize Git.
- Download and validate the dataset.

### Phase 2: Exploratory Data Analysis

- Understand the dataset.
- Analyze sensor readings.
- Examine target distribution.
- Identify potential data leakage.
- Generate visualizations.
- Document findings.

### Phase 3: Machine Learning Development

- Implement preprocessing.
- Engineer features.
- Train baseline models.
- Train classification models.
- Handle class imbalance.
- Perform cross-validation.
- Tune hyperparameters.
- Evaluate final models.
- Select a model.
- Save model artifacts.

### Phase 4: Explainable AI

- Implement global feature importance.
- Implement individual SHAP explanations.
- Validate explanation outputs.
- Save visualization artifacts.

### Phase 5: Backend Development

- Initialize FastAPI.
- Configure PostgreSQL.
- Create database models.
- Implement prediction services.
- Implement prediction APIs.
- Add machine management.
- Add prediction history.
- Add batch prediction.
- Add authentication.
- Add alerts.
- Write tests.

### Phase 6: Frontend Development

- Initialize Next.js.
- Establish design system.
- Create dashboard layout.
- Build prediction form.
- Integrate prediction API.
- Create machine management pages.
- Build model performance dashboard.
- Add prediction history.
- Add batch upload.
- Add authentication pages.
- Implement alerts and maintenance pages.

### Phase 7: Integration and Testing

- Test complete application workflows.
- Fix integration issues.
- Validate model predictions.
- Validate database operations.
- Test authentication and authorization.
- Review application security.
- Improve error handling.
- Optimize performance.

### Phase 8: Deployment and Documentation

- Configure Docker.
- Configure GitHub Actions.
- Prepare deployment configuration.
- Deploy approved services.
- Complete project documentation.
- Capture application screenshots.
- Prepare interview documentation.

## 20. MVP Acceptance Criteria

Prioritize a functional minimum viable product before adding advanced features.

The MVP is complete when:

- The dataset has been analyzed.
- At least three meaningful classification models and a baseline have been evaluated.
- Data leakage has been prevented.
- The best model has been selected using appropriate evaluation metrics.
- The complete inference pipeline has been serialized.
- FastAPI serves actual machine learning predictions.
- Users can enter operational sensor readings through a Next.js interface.
- Prediction results show estimated failure probability and risk category.
- Model performance is displayed using actual evaluation results.
- Prediction history is stored in PostgreSQL.
- Basic explainability is available.
- Important workflows are tested.
- The README explains how to reproduce the results.

Advanced authentication, maintenance management, sensor simulation, notifications, and advanced analytics should be implemented only after the MVP works correctly.

## 21. Interview Preparation Requirements

Since this project is intended for AI/ML and Full-Stack Engineer interviews, create a dedicated technical explanation document covering:

### Machine Learning

- What is supervised learning?
- Why is this a classification problem?
- Why is the dataset imbalanced?
- Why is accuracy insufficient?
- How does Logistic Regression work?
- How does a Decision Tree work?
- How does Random Forest work?
- How does XGBoost work?
- What is feature engineering?
- What is cross-validation?
- What is data leakage?
- What is overfitting?
- Why was the final model selected?
- How do precision and recall differ?
- What is a confusion matrix?
- What are ROC-AUC and PR-AUC?
- What is probability calibration?
- How do classification thresholds affect predictions?
- How does SHAP work?
- What are the limitations of the dataset?

### Software Engineering

- Why was FastAPI selected?
- How does the frontend communicate with the backend?
- How does the application validate incoming sensor readings?
- How is the ML model loaded?
- How does the system maintain training and inference consistency?
- How is PostgreSQL structured?
- How does authentication work?
- How are errors handled?
- How is the application tested?
- How is the application deployed using Docker?
- How would the application scale?
- How would real IoT sensors be integrated in the future?

Base answers on the actual implementation rather than generic theory alone.

## 22. Instructions for the AI Coding Assistant

Before implementation:

1. Inspect the existing files and repository structure.
2. Determine which dependencies and tools are already available.
3. Identify architectural risks and dataset limitations.
4. Prepare a phased implementation plan.
5. Create a development task checklist.

During implementation:

- Work incrementally.
- Complete one logical component at a time.
- Explain important technical decisions.
- Provide exact commands to run.
- Generate complete, functional code.
- Test each component.
- Inspect errors before attempting fixes.
- Avoid modifying unrelated code.
- Preserve working functionality.
- Update documentation alongside implementation.
- Do not fabricate results.
- Do not claim tests passed unless they were actually executed successfully.
- Do not silently introduce additional infrastructure or paid services.

After each phase, provide:

- Summary of completed work.
- Files created or modified.
- Commands executed.
- Test results.
- Important technical concepts learned.
- Known limitations.
- Remaining tasks.
- Suggested Git commit message.

Help me understand the code rather than treating me only as a project operator. Explain critical functions, algorithms, design decisions, and trade-offs.

## 23. Initial Task

Start with Phase 1 only.

First provide:

1. Project requirement analysis.
2. Recommended system architecture.
3. Machine learning workflow.
4. Proposed database schema.
5. Finalized technology stack.
6. Repository structure.
7. Phased implementation plan.
8. MVP scope.
9. Potential technical risks.
10. Dataset limitations and data leakage prevention strategy.

Then establish the project structure, configure the Python environment, download the official AI4I dataset, validate it, and create the initial dataset exploration notebook.

Do not start frontend dashboard development until the machine learning pipeline has been implemented, evaluated, and validated.

The final goal is to build a technically sound, reproducible, professional predictive maintenance application that demonstrates genuine machine learning knowledge and full-stack software engineering skills.