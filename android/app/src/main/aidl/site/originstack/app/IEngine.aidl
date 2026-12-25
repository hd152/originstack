package site.originstack.app;

interface IEngine {
    /** Call a function of src/android_run.py by name; text in, text (or null) out. */
    String call(String function, in String[] args);
}
