package dev.npu.assistant;

/** The Rust library: see src/android.rs. */
final class Native {
    static {
        System.loadLibrary("assistant");
    }

    /** Starts loading the models, once. */
    static native void load(String whisper, String chat, String cache);

    /** Asks the question in 16 kHz mono audio; false if busy. */
    static native boolean ask(short[] pcm);

    /** Asks the question in a WAV file; false if busy. For tests. */
    static native boolean askFile(String path);

    /** Asks a typed question; false if busy. */
    static native boolean askText(String text);

    /** Status, question, answer, ready and busy, separated by U+001F. */
    static native String poll();
}
