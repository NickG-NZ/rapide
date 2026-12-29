"""Apply only to the throwaway Modal source layer at bc091b6."""
from pathlib import Path

gpu = Path('rapide/gpu')


def edit(file, changes):
    path = gpu / file
    text = path.read_text()
    for old, new in changes:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path.write_text(text)


edit('contacts.hpp', [
    ('struct ContactSolverOptions {', '''enum class Experiment { Production, Admm, Newton, Hybrid, Matched };
struct ContactSolverOptions {
  Experiment experiment = Experiment::Production;
  bool snapshot = false, verify_inputs = false;'''),
    ('struct ContactSolveReport {', '''struct ContactSolveReport {
  int attempts = 0, evaluations = 0, corrections = 0, factors = 0, shifts = 0;
  unsigned long long input_tag = 0;'''),
])
# Preserve the reference state, its previous impulses, and the detector buffer.
# On rejection get the scratch reports without charging a download or exception.
edit('batch.cpp', [
    ('struct BatchSimulator::Impl {', '''struct BatchSimulator::Impl {
  bool snapshot = false;'''),
    ('packed.data(), p.current,\n                        packed.size()',
     'packed.data(), p.snapshot ? p.candidate : p.current,\n                        packed.size()'),
    ('reports.data(), p.committed_contact_reports,',
     'reports.data(), p.snapshot ? p.contact_ws.reports : p.committed_contact_reports,'),
    ('  if (!success) {\n    std::vector<ContactSolveReport>', '''  p.snapshot = options.snapshot;
  if (!success && !p.snapshot) {
    std::vector<ContactSolveReport>'''),
    ('  std::swap(p.current, p.candidate);\n  std::swap(p.committed_contact_reports, p.contact_ws.reports);',
     '''  if (p.snapshot) {
    p.timings = timings;
    return;
  }
  std::swap(p.current, p.candidate);
  std::swap(p.committed_contact_reports, p.contact_ws.reports);'''),
])

# Compare all three solvers on the same reduced warp. Newton-only uses the
# production routine, with one fixed-point projection to certify its answer.
# It cannot take an ADMM linear solve or retry with another solver.
verify = '''
  const auto mode = options.experiment;
  if constexpr (small && !predict_delta) {
    if (offset && cones && n && options.verify_inputs && !lane) {
      // Diagnostic only. Fingerprint all columns, RHS and initial impulse.
      unsigned long long tag = 1;
      for (int i=0; i<n*(n+1); ++i) tag = 31*tag + __double_as_longlong(h[i]);
      for (int i=0; i<n; ++i) tag = 31*tag + __double_as_longlong(z[i]);
      report.input_tag = tag;
    }
    __syncwarp();
    if (mode == Experiment::Newton && n > 0) {
      bool solved = false;
      if (offset && cones) {
        for (double shift : {1e-9,1e-7,1e-6,1e-5,1e-4}) {
          if (refine_grazing(h,l,n,pitch,rhs,mu,rho,shift,x,z,dual,report)) {
            solved = true;
            break;
          }
        }
      }
      if (!solved) {
        if (!lane) {
          report.status = 5;
          reject_contact(report, failure);
        }
        return;
      }
      seeded = true;
      options.max_iterations = 1;
    }
  }
'''
edit('contact_kernels.cu', [
    ('    report.inner_iterations = 0;', '''    report.inner_iterations = 0;
    report.attempts = report.evaluations = report.corrections = 0;
    report.factors = report.shifts = 0;
    report.input_tag = 0;'''),
    ('               double *dual) {\n  const int lane = threadIdx.x;\n  const int first = lane < n ? lane / 3 * 3 : 0;',
     '''               double *dual, ContactSolveReport &stats) {
  const int lane = threadIdx.x;
  if (!lane) ++stats.attempts;
  const int first = lane < n ? lane / 3 * 3 : 0;'''),
    ('    double g = -rhs;\n    for (int j = 0; j < n; ++j) {\n      const double pj',
     '''    if (!lane) ++stats.evaluations;
    double g = -rhs;
    for (int j = 0; j < n; ++j) {
      const double pj'''),
    ('      dual[lane] = u;\n      __syncwarp();\n      return true;',
     '''      dual[lane] = u;
      if (!lane) ++stats.corrections;
      __syncwarp();
      return true;'''),
    ('  ContactHistory history;', verify + '  ContactHistory history;'),
    ('(predict_delta ? 1 : 2); ++pass)', '(predict_delta || mode != Experiment::Production ? 1 : 2); ++pass)'),
    ('const bool plain = pass > 0;\n  if (plain)', 'const bool plain = pass > 0 || mode == Experiment::Matched;\n  if (pass > 0)'),
    ('    if (need_factor && !reuse) {', '''    if (need_factor && !reuse) {
      if (!lane) ++report.factors;'''),
    ('report.iterations = iteration + pass * options.max_iterations;',
     'report.iterations = mode == Experiment::Newton ? 0 : iteration + pass * options.max_iterations;'),
    ('if (offset && cones && iteration >= 200 && iteration % 100 == 0 &&',
     'if (mode == Experiment::Production && offset && cones && iteration >= 200 && iteration % 100 == 0 &&'),
    ('if ((sliding || (late && iteration % 100 == 0)) &&',
     'if (mode != Experiment::Admm && (sliding || (late && iteration % 100 == 0)) &&'),
    ('      if (rho != old) {', '''      if (rho != old) {
        if (!lane) ++report.shifts;'''),
])
src = gpu / 'contact_kernels.cu'
s = src.read_text()
start = s.index('if ((late && refine_grazing')
end = s.index('            continue;', start)
calls = s[start:end]
assert calls.count('dual)') == 5
src.write_text(s[:start] + calls.replace('dual)', 'dual, report)') + s[end:])
