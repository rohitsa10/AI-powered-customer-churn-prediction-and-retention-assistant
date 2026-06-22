import { useMemo, useRef, useState } from 'react'
import axios from 'axios'
import './App.css'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

const riskToClass = {
  'Low Risk': 'risk-low',
  'Medium Risk': 'risk-medium',
  'High Risk': 'risk-high',
}

function App() {
  const [form, setForm] = useState({
    // Categorical fields (must match backend/app.py keys)
    gender: '',
    SeniorCitizen: '',
    Partner: '',
    Dependents: '',
    PhoneService: '',
    InternetService: '',
    Contract: '',
    PaymentMethod: '',
    PaperlessBilling: '',

    // Numeric fields
    tenure: '',
    MonthlyCharges: '',
    TotalCharges: '',
  })

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  const numericFields = useMemo(
    () => ['tenure', 'MonthlyCharges', 'TotalCharges'],
    [],
  )

  const canSubmit = useMemo(() => {
    const numericOk = numericFields.every((k) => {
      if (form[k] === '') return false
      return !Number.isNaN(Number(form[k]))
    })

    const categoricalOk = [
      'gender',
      'SeniorCitizen',
      'Partner',
      'Dependents',
      'PhoneService',
      'InternetService',
      'Contract',
      'PaymentMethod',
      'PaperlessBilling',
    ].every((k) => form[k] !== '')

    return numericOk && categoricalOk
  }, [form, numericFields])

  async function onSubmit(e) {
    e.preventDefault()
    setError('')
    setResult(null)

    if (!canSubmit) {
      setError('Please complete all fields with valid values.')
      return
    }

    setLoading(true)
    try {
      const payload = {
        gender: form.gender,
        SeniorCitizen: form.SeniorCitizen,
        Partner: form.Partner,
        Dependents: form.Dependents,
        PhoneService: form.PhoneService,
        InternetService: form.InternetService,
        Contract: form.Contract,
        PaymentMethod: form.PaymentMethod,
        PaperlessBilling: form.PaperlessBilling,
        tenure: Number(form.tenure),
        MonthlyCharges: Number(form.MonthlyCharges),
        TotalCharges: Number(form.TotalCharges),
      }

      const response = await axios.post(`${API_BASE_URL}/predict`, payload)
      const data = response.data

      setResult({
        prediction: data.prediction,
        churnProbabilityPercent: data.churn_probability_percent,
        riskLevel: data.risk_level,
      })
    } catch (err) {
      const msg =
        err?.response?.data?.detail ||
        err?.message ||
        'Request failed. Please check your backend URL and inputs.'
      setError(String(msg))
    } finally {
      setLoading(false)
    }
  }

  const churnText = result?.prediction === 1 ? 'Yes (Churn)' : 'No (Retain)'
  const riskClass = result?.riskLevel ? riskToClass[result.riskLevel] : ''

  // -----------------------------
  // Chatbot state (stateless)
  // -----------------------------
  const [chatInput, setChatInput] = useState('')
  const [chatLoading, setChatLoading] = useState(false)
  const [chatError, setChatError] = useState('')
  const [chatMessages, setChatMessages] = useState([
    {
      role: 'ai',
      content:
        'Ask me about customer churn, retention strategies, or what factors could increase churn risk.',
    },
  ])

  const chatEndRef = useRef(null)

  function scrollChatToBottom() {
    setTimeout(() => {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
    }, 0)
  }

  const predictionContext = useMemo(() => {
    if (!result) return null

    // Include the exact customer inputs (stateless context)
    const customer_data = {
      gender: form.gender,
      SeniorCitizen: form.SeniorCitizen,
      Partner: form.Partner,
      Dependents: form.Dependents,
      PhoneService: form.PhoneService,
      InternetService: form.InternetService,
      Contract: form.Contract,
      PaymentMethod: form.PaymentMethod,
      PaperlessBilling: form.PaperlessBilling,
      tenure: Number(form.tenure),
      MonthlyCharges: Number(form.MonthlyCharges),
      TotalCharges: Number(form.TotalCharges),
    }

    return {
      prediction: result.prediction,
      churn_probability: result.churnProbabilityPercent,
      risk_level: result.riskLevel,
      customer_data,
    }
  }, [result, form])

  async function sendChat() {
    const question = chatInput.trim()
    if (!question) return

    setChatError('')
    setChatLoading(true)

    const userMessage = { role: 'user', content: question }
    const nextMessages = [...chatMessages, userMessage]
    setChatMessages(nextMessages)
    setChatInput('')

    try {
      const payload = {
        question,
        ...(predictionContext
          ? {
              prediction: predictionContext.prediction,
              churn_probability: predictionContext.churn_probability,
              risk_level: predictionContext.risk_level,
              customer_data: predictionContext.customer_data,
            }
          : {}),
        // keep stateless: no history by default; can be added later
      }

      const response = await axios.post(`${API_BASE_URL}/chat`, payload)
      const answer = response?.data?.answer || 'No response.'

      setChatMessages((msgs) => [...msgs, { role: 'ai', content: answer }])
      scrollChatToBottom()
    } catch (err) {
      const msg =
        err?.response?.data?.detail ||
        err?.response?.data?.message ||
        err?.message ||
        'Chat request failed.'
      setChatError(String(msg))
    } finally {
      setChatLoading(false)
    }
  }

  return (
    <div className="page">
      <header className="header">
        <h1>Customer Churn Prediction</h1>
        <p>Enter customer details to get a churn prediction.</p>
      </header>

      <main className="content">
        <form className="card form-card" onSubmit={onSubmit}>
          <h2>Customer data</h2>

          <div className="grid">
            {/* Categorical */}
            <label className="field">
              <span>Gender</span>
              <select
                value={form.gender}
                onChange={(e) => setForm((s) => ({ ...s, gender: e.target.value }))}
                disabled={loading}
                required
              >
                <option value="" disabled>
                  Select gender
                </option>
                <option value="Male">Male</option>
                <option value="Female">Female</option>
              </select>
            </label>

            <label className="field">
              <span>Senior Citizen</span>
              <select
                value={form.SeniorCitizen}
                onChange={(e) => setForm((s) => ({ ...s, SeniorCitizen: e.target.value }))}
                disabled={loading}
                required
              >
                <option value="" disabled>
                  Select
                </option>
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </label>

            <label className="field">
              <span>Partner</span>
              <select
                value={form.Partner}
                onChange={(e) => setForm((s) => ({ ...s, Partner: e.target.value }))}
                disabled={loading}
                required
              >
                <option value="" disabled>
                  Select
                </option>
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </label>

            <label className="field">
              <span>Dependents</span>
              <select
                value={form.Dependents}
                onChange={(e) => setForm((s) => ({ ...s, Dependents: e.target.value }))}
                disabled={loading}
                required
              >
                <option value="" disabled>
                  Select
                </option>
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </label>

            <label className="field">
              <span>Phone Service</span>
              <select
                value={form.PhoneService}
                onChange={(e) => setForm((s) => ({ ...s, PhoneService: e.target.value }))}
                disabled={loading}
                required
              >
                <option value="" disabled>
                  Select
                </option>
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </label>

            <label className="field">
              <span>Internet Service</span>
              <select
                value={form.InternetService}
                onChange={(e) => setForm((s) => ({ ...s, InternetService: e.target.value }))}
                disabled={loading}
                required
              >
                <option value="" disabled>
                  Select
                </option>
                <option value="DSL">DSL</option>
                <option value="Fiber optic">Fiber optic</option>
                <option value="No">No</option>
              </select>
            </label>

            <label className="field">
              <span>Contract</span>
              <select
                value={form.Contract}
                onChange={(e) => setForm((s) => ({ ...s, Contract: e.target.value }))}
                disabled={loading}
                required
              >
                <option value="" disabled>
                  Select
                </option>
                <option value="Month-to-month">Month-to-month</option>
                <option value="One year">One year</option>
                <option value="Two year">Two year</option>
              </select>
            </label>

            <label className="field">
              <span>Payment Method</span>
              <select
                value={form.PaymentMethod}
                onChange={(e) => setForm((s) => ({ ...s, PaymentMethod: e.target.value }))}
                disabled={loading}
                required
              >
                <option value="" disabled>
                  Select
                </option>
                <option value="Electronic check">Electronic check</option>
                <option value="Mailed check">Mailed check</option>
                <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                <option value="Credit card (automatic)">Credit card (automatic)</option>
              </select>
            </label>

            <label className="field">
              <span>Paperless Billing</span>
              <select
                value={form.PaperlessBilling}
                onChange={(e) => setForm((s) => ({ ...s, PaperlessBilling: e.target.value }))}
                disabled={loading}
                required
              >
                <option value="" disabled>
                  Select
                </option>
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </label>

            <label className="field">
              <span>Tenure</span>
              <input
                type="number"
                step="any"
                value={form.tenure}
                onChange={(e) => setForm((s) => ({ ...s, tenure: e.target.value }))}
                placeholder="e.g. 12"
                disabled={loading}
                required
              />
            </label>

            <label className="field">
              <span>Monthly Charges</span>
              <input
                type="number"
                step="any"
                value={form.MonthlyCharges}
                onChange={(e) => setForm((s) => ({ ...s, MonthlyCharges: e.target.value }))}
                placeholder="e.g. 70.35"
                disabled={loading}
                required
              />
            </label>

            <label className="field">
              <span>Total Charges</span>
              <input
                type="number"
                step="any"
                value={form.TotalCharges}
                onChange={(e) => setForm((s) => ({ ...s, TotalCharges: e.target.value }))}
                placeholder="e.g. 850.10"
                disabled={loading}
                required
              />
            </label>
          </div>

          <button className="btn" type="submit" disabled={!canSubmit || loading}>
            {loading ? 'Predicting...' : 'Predict churn'}
          </button>

          {error ? (
            <div className="error" role="alert">
              {error}
            </div>
          ) : null}
        </form>

        <section className="card result-card" aria-live="polite">
          <h2>Prediction</h2>

          {result ? (
            <>
              <div className="result-row">
                <div className="label">Churn</div>
                <div className="value">{churnText}</div>
              </div>

              <div className="result-row">
                <div className="label">Probability</div>
                <div className="value">
                  {typeof result.churnProbabilityPercent === 'number'
                    ? `${result.churnProbabilityPercent.toFixed(2)}%`
                    : `${(result.churnProbabilityPercent * 100).toFixed(2)}%`}
                </div>
              </div>

              <div className="result-row">
                <div className="label">Risk Level</div>
                <div className="value">
                  <span className={`risk-badge ${riskClass}`}>
                    {result?.riskLevel || '—'}
                  </span>
                </div>
              </div>

              <div className="hint">
                Risk is calculated from the model churn probability:
                0.00–0.30 Low, 0.30–0.70 Medium, 0.70–1.00 High.
              </div>

              <div className="chat-container">
                <h3>Churn Assistant</h3>

                <div className="chat-messages" role="log" aria-live="polite">
                  {chatMessages.map((m, idx) => (
                    <div
                      key={idx}
                      className={
                        m.role === 'user'
                          ? 'chat-message user'
                          : 'chat-message ai'
                      }
                    >
                      {m.content}
                    </div>
                  ))}
                  {chatLoading ? (
                    <div className="chat-message ai">Thinking...</div>
                  ) : null}
                  <div ref={chatEndRef} />
                </div>

                {chatError ? (
                  <div className="chat-error" role="alert">
                    {chatError}
                  </div>
                ) : null}

                <div className="chat-composer">
                  <input
                    className="chat-input"
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    placeholder="Ask about churn factors, retention, or next best actions..."
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault()
                        sendChat()
                      }
                    }}
                    disabled={chatLoading}
                  />
                  <button
                    className="chat-send-btn"
                    type="button"
                    onClick={sendChat}
                    disabled={chatLoading || !chatInput.trim()}
                  >
                    Send
                  </button>
                </div>
              </div>
            </>
          ) : (
            <div className="placeholder">
              Submit the form to see results and ask questions.
            </div>
          )}
        </section>
      </main>
    </div>
  )
}

export default App


