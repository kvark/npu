package dev.npu.assistant;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.graphics.Typeface;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.File;

/** Hold the button, ask, let go: Whisper hears the question, Qwen3 answers. */
public class MainActivity extends Activity {
    static final int RATE = 16000;
    /** What the encoder hears at most. */
    static final int MOST = 10 * RATE;

    TextView status, question, answer;
    EditText typed;
    Button talk, send;
    ScrollView scroll;
    final Handler handler = new Handler(Looper.getMainLooper());
    volatile boolean recording;
    Thread recorder;
    String shownAnswer = "";

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        int pad = dp(16);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(pad, pad, pad, pad);

        status = new TextView(this);
        status.setTextSize(14);
        status.setAlpha(0.7f);
        root.addView(status);

        question = new TextView(this);
        question.setTextSize(20);
        question.setTypeface(Typeface.DEFAULT_BOLD);
        question.setPadding(0, pad, 0, pad / 2);
        root.addView(question);

        scroll = new ScrollView(this);
        answer = new TextView(this);
        answer.setTextSize(20);
        answer.setTextIsSelectable(true);
        scroll.addView(answer);
        root.addView(scroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));

        LinearLayout row = new LinearLayout(this);
        typed = new EditText(this);
        typed.setHint("Or type a question");
        typed.setSingleLine(true);
        typed.setImeOptions(EditorInfo.IME_ACTION_SEND);
        typed.setOnEditorActionListener((v, action, event) -> {
            sendTyped();
            return true;
        });
        row.addView(typed, new LinearLayout.LayoutParams(0,
                LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        send = new Button(this);
        send.setText("Ask");
        send.setOnClickListener(v -> sendTyped());
        row.addView(send);
        root.addView(row);

        talk = new Button(this);
        talk.setText("Hold to talk");
        talk.setTextSize(22);
        talk.setGravity(Gravity.CENTER);
        talk.setOnTouchListener(this::onTalk);
        LinearLayout.LayoutParams big = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(120));
        big.topMargin = pad / 2;
        root.addView(talk, big);

        setContentView(root);

        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.RECORD_AUDIO}, 1);
        }
        File models = getExternalFilesDir(null);
        File whisper = new File(models, "whisper-tiny.en");
        File chat = new File(models, "Qwen3-0.6B");
        if (!whisper.isDirectory() || !chat.isDirectory()) {
            status.setText("Models go in " + models + ": whisper-tiny.en and Qwen3-0.6B");
        } else {
            Native.load(whisper.getPath(), chat.getPath(), getCacheDir().getPath());
        }
        handler.post(this::poll);
        wav = getIntent().getStringExtra("wav");
    }

    /** A WAV file to ask once the models are ready, for tests:
     * {@code am start -n dev.npu.assistant/.MainActivity --es wav <path>}. */
    String wav;

    @Override
    protected void onNewIntent(android.content.Intent intent) {
        super.onNewIntent(intent);
        wav = intent.getStringExtra("wav");
    }

    int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    boolean ready, busy;

    void poll() {
        String[] parts = Native.poll().split("\u001f", -1);
        if (parts.length == 5) {
            if (!parts[0].isEmpty() && !recording) status.setText(parts[0]);
            question.setText(parts[1]);
            if (!parts[2].equals(shownAnswer)) {
                shownAnswer = parts[2];
                answer.setText(shownAnswer.trim());
                scroll.post(() -> scroll.fullScroll(View.FOCUS_DOWN));
            }
            ready = parts[3].equals("1");
            busy = parts[4].equals("1");
            if (wav != null && ready && !busy && Native.askFile(wav)) {
                wav = null;
                shownAnswer = "";
                answer.setText("");
                busy = true;
            }
            boolean free = ready && !busy;
            talk.setEnabled(free || recording);
            send.setEnabled(free);
            talk.setText(recording ? "Listening… let go to ask"
                    : busy ? "Answering…" : "Hold to talk");
        }
        handler.postDelayed(this::poll, 100);
    }

    void sendTyped() {
        String text = typed.getText().toString().trim();
        if (text.isEmpty() || !Native.askText(text)) return;
        typed.setText("");
        typed.clearFocus();
        getSystemService(InputMethodManager.class)
                .hideSoftInputFromWindow(typed.getWindowToken(), 0);
        shownAnswer = "";
        answer.setText("");
    }

    boolean onTalk(View view, MotionEvent event) {
        switch (event.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                if (ready && !busy && !recording) startRecording();
                return true;
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_CANCEL:
                recording = false;
                return true;
        }
        return false;
    }

    void startRecording() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.RECORD_AUDIO}, 1);
            return;
        }
        int buffer = Math.max(AudioRecord.getMinBufferSize(RATE,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT), RATE / 5 * 2);
        AudioRecord record = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION,
                RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, buffer);
        if (record.getState() != AudioRecord.STATE_INITIALIZED) {
            status.setText("The microphone is not available");
            record.release();
            return;
        }
        recording = true;
        status.setText("Listening… up to 10 s");
        shownAnswer = "";
        answer.setText("");
        question.setText("");
        recorder = new Thread(() -> {
            short[] audio = new short[MOST];
            int length = 0;
            record.startRecording();
            while (recording && length < MOST) {
                int read = record.read(audio, length, Math.min(RATE / 10, MOST - length));
                if (read <= 0) break;
                length += read;
            }
            record.stop();
            record.release();
            recording = false;
            short[] heard = java.util.Arrays.copyOf(audio, length);
            // A press too short to say anything is no question.
            if (length > RATE / 4) Native.ask(heard);
        });
        recorder.start();
    }
}
