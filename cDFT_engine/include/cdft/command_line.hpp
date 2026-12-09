#pragma once

#include <cstdio>
#include <string>

namespace cdft {

/// ONE copy, shared by every app, of "say what was actually typed".
///
/// ⚠ WHY THIS EXISTS.  Until 2026-09-23 no app echoed its own command line: the
/// banner printed only DERIVED quantities (d_BH, the rung, the selectors), and the
/// `# ...` line at the top of an archived table was written by the DRIVER SCRIPT, not
/// by the engine.  So a run invoked directly -- by hand, by a new script, by another
/// session -- left no record of what it was asked to do, and a flag that silently went
/// missing left no trace at all.  That cost a real error: a driver moved `--rda-rule E`
/// out of its shared flag set, one arm applied an amplitude correction ALONE instead of
/// on top of the rule, and nothing gated it; it was caught only because the loading
/// moved the wrong way.  Recovering which arm had the flag required finding a banner
/// that only that code path prints and counting its occurrences.
///
/// ⚠ NECESSARY, NOT SUFFICIENT -- do not read this line as "the run is determined".
/// It records the REQUEST.  What the run actually did is the banner's derived lines,
/// and they can differ: `mof` also takes options from its input file (the command line
/// overrides the file, the file overrides the defaults), and `slit model=fmsa` builds
/// its diameters from T*_eff = tstar/eps, not from the `eps` printed here.  The two
/// kinds of line answer different questions and the engine owes the reader BOTH.
///
/// Emitted before parsing, so a run that dies in its own argument handling still says
/// what it was handed, and it carries argv[0] -- which binary ran, the one thing a
/// batch that straddled a rebuild cannot otherwise be untangled by.

/// Quote one argument so the echoed line can be pasted straight back into a shell.
/// Anything outside a conservative safe set is single-quoted, with embedded single
/// quotes spelled the only way a POSIX shell accepts: '\''.
inline std::string shell_quote(const char* s) {
    if (s == nullptr) return "''";
    const std::string a(s);
    if (a.empty()) return "''";
    bool safe = true;
    for (const unsigned char c : a) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
                     || (c >= '0' && c <= '9')
                     || c == '_' || c == '@' || c == '%' || c == '+' || c == '='
                     || c == ':' || c == ',' || c == '.' || c == '/' || c == '-';
        if (!ok) { safe = false; break; }
    }
    if (safe) return a;
    std::string out = "'";
    for (const char c : a) {
        if (c == '\'') out += "'\\''";
        else           out += c;
    }
    out += "'";
    return out;
}

/// The whole command line, verbatim and re-runnable, as the first line of the log.
inline std::string command_line(int argc, char** argv) {
    std::string line;
    for (int i = 0; i < argc; ++i) {
        if (i) line += ' ';
        line += shell_quote(argv[i]);
    }
    return line;
}

/// Print it, as a COMMENT line.
///
/// ⚠ THE `#` IS LOAD-BEARING and the prefix is pinned by test_command_line.
///
/// This line first shipped as `mof: command line: ...`, which collided with the apps'
/// own error prefix -- every diagnostic they emit is `mof: ` or `slit: `.  A harness
/// grepping `^mof: ` to detect engine errors therefore saw one in EVERY run the day
/// the echo landed, and a finish-detector built on it marked every run finished.
/// Reported within a day by a peer session whose detector did exactly that; the
/// workaround there was `^mof: (?!command line:)`, which every other harness would
/// also have had to learn.
///
/// A provenance line is not a diagnostic, so it should not wear the diagnostic's
/// prefix.  `#` is what this repo's decks and archive headers already use for exactly
/// this, and it makes the line paste directly into one.  Changing it costs nothing
/// because the echo is a day old; leaving it would have cost every parser that keys
/// on the error prefix, silently.
/// The line exactly as it is printed, so a test can pin the prefix.  Returning it
/// rather than only printing it is what lets `test_command_line` assert that it does
/// NOT begin with the app's error prefix -- an invariant no one can restore by reading
/// the comment above, because the comment is what a reverting edit deletes first.
inline std::string command_line_banner(int argc, char** argv, const char* tag) {
    return std::string("# ") + tag + " command line: " + command_line(argc, argv);
}

inline void echo_command_line(int argc, char** argv, const char* tag) {
    std::printf("%s\n", command_line_banner(argc, argv, tag).c_str());
}

}  // namespace cdft
