CREATE TABLE IF NOT EXISTS training_data (
    id SERIAL PRIMARY KEY,
    text TEXT NOT NULL,
    label VARCHAR(255),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE
);

CREATE TABLE IF NOT EXISTS prediction_logs (
    id SERIAL PRIMARY KEY,
    input_text TEXT NOT NULL,
    output_text TEXT,
    latency_seconds INTEGER,
    status VARCHAR(50) NOT NULL DEFAULT 'success',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_training_data_created_at ON training_data(created_at);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_created_at ON prediction_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_status ON prediction_logs(status);

INSERT INTO training_data (id, text, label) VALUES 
    (1, 'hello world', 'greeting'),
    (2, 'как дела?', 'greeting'),
    (3, 'расскажи о себе', 'question')
ON CONFLICT (id) DO NOTHING;

