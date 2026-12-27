#ifdef FINUFFT_USE_DUCC0
// ducc0's public fft.h only declares c2c; the header-only definition lives in
// fftnd_impl.h, so that is the header to include. Needed for do_fft's body only.
#include "ducc0/fft/fftnd_impl.h"
#endif

// --- Inlined from (now-deleted) detail/fft.hpp ---
// Full definition of Finufft_FFT_plan.
// DUCC0 path:   no-op stub (ducc0 headers only needed in do_fft body above).
// admiral path: one axis_plan per grid axis and direction.
// FFTW path:    full float/double specialisations (includes fftw3.h here).

#ifdef FINUFFT_USE_DUCC0
#include <complex>

template<typename T> class Finufft_FFT_plan {
public:
  [[maybe_unused]] Finufft_FFT_plan(void (*)(void *) = nullptr,
                                    void (*)(void *) = nullptr, void * = nullptr) {}
  // deleting these operations to be consistent with the FFTW plans (see below)
  Finufft_FFT_plan(const Finufft_FFT_plan &)            = delete;
  Finufft_FFT_plan &operator=(const Finufft_FFT_plan &) = delete;
  [[maybe_unused]] void plan(const std::vector<int> & /*dims*/, size_t /*batchSize*/,
                             int /*sign*/, int /*options*/, int /*nthreads*/) {}

  [[maybe_unused]] static void forget_wisdom() {}
  [[maybe_unused]] static void cleanup() {}
  [[maybe_unused]] static void cleanup_threads() {}
};

#elif defined(FINUFFT_USE_ADMIRAL)
#include <admiral/admiral.hpp>
#include <complex>
#include <vector>

template<typename T> class Finufft_FFT_plan {
public:
  [[maybe_unused]] Finufft_FFT_plan(void (*)(void *) = nullptr,
                                    void (*)(void *) = nullptr, void * = nullptr) {}
  Finufft_FFT_plan(const Finufft_FFT_plan &)            = delete;
  Finufft_FFT_plan &operator=(const Finufft_FFT_plan &) = delete;

  // The array shape is {batchSize, dims...}. Axis 0 is the batch, axes 1..dim the grid.
  void plan(const std::vector<int> &dims, size_t batchSize, int /*sign*/, int options,
            int nthreads) {
    std::vector<size_t> shape{batchSize};
    size_t bytes = sizeof(std::complex<T>);
    for (int n : dims) {
      shape.push_back(size_t(n));
      bytes *= size_t(n);
    }
    by_row_ = nthreads == 1 && bytes > (size_t(1) << 20);
    // The FFTW_ESTIMATE bit (64, also set in the -1 default) selects the cost model;
    // without it admiral times the candidate routes, as FFTW_MEASURE does.
    const admiral::options o{size_t(nthreads), (options & 64) ? admiral::effort::estimate
                                                              : admiral::effort::measure};
    fwd_.clear();
    bwd_.clear();
    for (size_t ax = 1; ax < shape.size(); ++ax) {
      fwd_.emplace_back(shape, ax, true, o);
      bwd_.emplace_back(shape, ax, false, o);
    }
  }
  // Unnormalized transform of axis `ax` over the box [lo, hi), plus the second band
  // [lo2, hi2) of the last axis when it is not empty.
  void execute(std::complex<T> *data, bool forward, size_t ax,
               const std::vector<size_t> &lo, const std::vector<size_t> &hi,
               size_t lo2 = 0, size_t hi2 = 0) const {
    const auto &p = (forward ? fwd_ : bwd_)[ax - 1];
    if (lo2 == hi2) return p.execute(data, lo, hi, T(1));
    // A 3D grid larger than the L2 cache takes up to 1.1 times as long with one band
    // after the other. A smaller grid does not pay for a call per row, and more threads
    // need all the rows in one parallel call.
    const size_t row  = lo.size() == 4 ? 3 - ax : 0,
                 step = by_row_ ? 1 : hi[row] - lo[row];
    auto from = lo, to = hi;
    for (size_t r = lo[row]; r < hi[row]; r += step) {
      from[row]   = r;
      to[row]     = r + step;
      from.back() = lo.back();
      to.back()   = hi.back();
      p.execute(data, from, to, T(1));
      from.back() = lo2;
      to.back()   = hi2;
      p.execute(data, from, to, T(1));
    }
  }

  [[maybe_unused]] static void forget_wisdom() {}
  [[maybe_unused]] static void cleanup() {}
  [[maybe_unused]] static void cleanup_threads() {}

private:
  std::vector<admiral::axis_plan<T>> fwd_, bwd_;
  bool by_row_ = false; // execute() runs both bands of a row before the next row
};

#else                       // FFTW path

//clang-format off
#include <complex>
#include <fftw3.h>          // (after complex) needed so can typedef FFTW_CPX
//clang-format on
#include <array>
#include <cstdint>          // uint64_t
#include <finufft/simd.hpp> // xsimd::aligned_allocator
#include <mutex>
#include <vector>

template<typename T> class Finufft_FFT_plan {};

template<> class Finufft_FFT_plan<float> {
private:
  static std::mutex &mut() {
    static std::mutex mut_;
    return mut_;
  }
  fftwf_plan plan_, plan_adj_;

  void (*fftw_lock_fun)(void *);   // Function ptr that locks the FFTW planner
  void (*fftw_unlock_fun)(void *); // Function ptr that unlocks the FFTW planner
  void *lock_data;
  void lock() { fftw_lock_fun ? fftw_lock_fun(lock_data) : mut().lock(); }
  void unlock() { fftw_lock_fun ? fftw_unlock_fun(lock_data) : mut().unlock(); }

public:
  [[maybe_unused]] Finufft_FFT_plan(void (*fftw_lock_fun_)(void *)   = nullptr,
                                    void (*fftw_unlock_fun_)(void *) = nullptr,
                                    void *lock_data_                 = nullptr)
      : plan_(nullptr), plan_adj_(nullptr), fftw_lock_fun(fftw_lock_fun_),
        fftw_unlock_fun(fftw_unlock_fun_), lock_data(lock_data_) {
    lock();
#ifdef _OPENMP
    static bool initialized = false;
    if (!initialized) {
      fftwf_init_threads();
      initialized = true;
    }
#endif
    unlock();
  }
  // we have raw pointers in the object (the FFTW plans).
  // If we allow copying those, we end up destroying the plans multiple times.
  Finufft_FFT_plan(const Finufft_FFT_plan &) = delete;
  [[maybe_unused]] ~Finufft_FFT_plan() {
    lock();
    fftwf_destroy_plan(plan_);
    fftwf_destroy_plan(plan_adj_);
    unlock();
  }
  Finufft_FFT_plan &operator=(const Finufft_FFT_plan &) = delete;

  void plan [[maybe_unused]] (const std::vector<int> &dims, size_t batchSize, int sign,
                              int options, int nthreads) {
    uint64_t nf = 1;
    for (auto i : dims) nf *= i;
    // FFTW_ESTIMATE never touches the buffer; FFTW_MEASURE etc. run trial FFTs.
    // Use a 1-element dummy for ESTIMATE, full aligned buffer otherwise.
    using cpxf = std::complex<float>;
    using fvec = std::vector<cpxf, xsimd::aligned_allocator<cpxf, 64>>;
    alignas(64) std::array<cpxf, 1> dummy{};
    fvec buf(options & FFTW_ESTIMATE ? 0 : nf * batchSize);
    auto *ptr =
        reinterpret_cast<fftwf_complex *>(buf.empty() ? dummy.data() : buf.data());
    lock();
    if (plan_) {
      fftwf_destroy_plan(plan_);
      plan_ = nullptr;
    }
    if (plan_adj_) {
      fftwf_destroy_plan(plan_adj_);
      plan_adj_ = nullptr;
    }
#ifdef _OPENMP
    fftwf_plan_with_nthreads(nthreads);
#endif
    plan_     = fftwf_plan_many_dft(int(dims.size()), dims.data(), int(batchSize), ptr,
                                    nullptr, 1, int(nf), ptr, nullptr, 1, int(nf), sign,
                                    unsigned(options));
    plan_adj_ = fftwf_plan_many_dft(int(dims.size()), dims.data(), int(batchSize), ptr,
                                    nullptr, 1, int(nf), ptr, nullptr, 1, int(nf), -sign,
                                    unsigned(options));
    unlock();
  }
  void execute [[maybe_unused]] (std::complex<float> *data) const {
    fftwf_execute_dft(plan_, reinterpret_cast<fftwf_complex *>(data),
                      reinterpret_cast<fftwf_complex *>(data));
  }
  void execute_adjoint [[maybe_unused]] (std::complex<float> *data) const {
    fftwf_execute_dft(plan_adj_, reinterpret_cast<fftwf_complex *>(data),
                      reinterpret_cast<fftwf_complex *>(data));
  }

  static void forget_wisdom [[maybe_unused]] () { fftwf_forget_wisdom(); }
  static void cleanup [[maybe_unused]] () { fftwf_cleanup(); }
  static void cleanup_threads [[maybe_unused]] () {
#ifdef _OPENMP
    fftwf_cleanup_threads();
#endif
  }
};

template<> class Finufft_FFT_plan<double> {
private:
  static std::mutex &mut() {
    static std::mutex mut_;
    return mut_;
  }
  fftw_plan plan_, plan_adj_;

  void (*fftw_lock_fun)(void *);   // Function ptr that locks the FFTW planner
  void (*fftw_unlock_fun)(void *); // Function ptr that unlocks the FFTW planner
  void *lock_data;
  void lock() { fftw_lock_fun ? fftw_lock_fun(lock_data) : mut().lock(); }
  void unlock() { fftw_lock_fun ? fftw_unlock_fun(lock_data) : mut().unlock(); }

public:
  [[maybe_unused]] Finufft_FFT_plan(void (*fftw_lock_fun_)(void *)   = nullptr,
                                    void (*fftw_unlock_fun_)(void *) = nullptr,
                                    void *lock_data_                 = nullptr)
      : plan_(nullptr), plan_adj_(nullptr), fftw_lock_fun(fftw_lock_fun_),
        fftw_unlock_fun(fftw_unlock_fun_), lock_data(lock_data_) {
    lock();
#ifdef _OPENMP
    static bool initialized = false;
    if (!initialized) {
      fftw_init_threads();
      initialized = true;
    }
#endif
    unlock();
  }
  Finufft_FFT_plan(const Finufft_FFT_plan &) = delete;
  [[maybe_unused]] ~Finufft_FFT_plan() {
    lock();
    fftw_destroy_plan(plan_);
    fftw_destroy_plan(plan_adj_);
    unlock();
  }
  Finufft_FFT_plan &operator=(const Finufft_FFT_plan &) = delete;

  void plan [[maybe_unused]] (const std::vector<int> &dims, size_t batchSize, int sign,
                              int options, int nthreads) {
    uint64_t nf = 1;
    for (auto i : dims) nf *= i;
    // FFTW_ESTIMATE never touches the buffer; FFTW_MEASURE etc. run trial FFTs.
    // Use a 1-element dummy for ESTIMATE, full aligned buffer otherwise.
    using cpxd = std::complex<double>;
    using fvec = std::vector<cpxd, xsimd::aligned_allocator<cpxd, 64>>;
    alignas(64) std::array<cpxd, 1> dummy{};
    fvec buf(options & FFTW_ESTIMATE ? 0 : nf * batchSize);
    auto *ptr = reinterpret_cast<fftw_complex *>(buf.empty() ? dummy.data() : buf.data());
    lock();
    if (plan_) {
      fftw_destroy_plan(plan_);
      plan_ = nullptr;
    }
    if (plan_adj_) {
      fftw_destroy_plan(plan_adj_);
      plan_adj_ = nullptr;
    }
#ifdef _OPENMP
    fftw_plan_with_nthreads(nthreads);
#endif
    plan_ =
        fftw_plan_many_dft(int(dims.size()), dims.data(), int(batchSize), ptr, nullptr, 1,
                           int(nf), ptr, nullptr, 1, int(nf), sign, unsigned(options));
    plan_adj_ =
        fftw_plan_many_dft(int(dims.size()), dims.data(), int(batchSize), ptr, nullptr, 1,
                           int(nf), ptr, nullptr, 1, int(nf), -sign, unsigned(options));
    unlock();
  }
  void execute [[maybe_unused]] (std::complex<double> *data) const {
    fftw_execute_dft(plan_, reinterpret_cast<fftw_complex *>(data),
                     reinterpret_cast<fftw_complex *>(data));
  }
  void execute_adjoint [[maybe_unused]] (std::complex<double> *data) const {
    fftw_execute_dft(plan_adj_, reinterpret_cast<fftw_complex *>(data),
                     reinterpret_cast<fftw_complex *>(data));
  }

  static void forget_wisdom [[maybe_unused]] () { fftw_forget_wisdom(); }
  static void cleanup [[maybe_unused]] () { fftw_cleanup(); }
  static void cleanup_threads [[maybe_unused]] () {
#ifdef _OPENMP
    fftw_cleanup_threads();
#endif
  }
};

#endif               // FFT backend

#include <algorithm> // IWYU pragma: keep   // std::min (DUCC0 path)
#include <cstddef>           // size_t
#include <cstdio>            // stderr
#include <finufft/plan.hpp>  // FINUFFT_PLAN_T (includes FFT forward decl)
#include <finufft/utils.hpp> // CNTime
#include <finufft_errors.h>  // FINUFFT_ERR_MAXNALLOC
#include <limits>            // std::numeric_limits

// --- Finufft_FFT_plan_deleter (defined here where Finufft_FFT_plan is complete) ---
template<typename T>
void Finufft_FFT_plan_deleter<T>::operator()(Finufft_FFT_plan<T> *p) const {
  delete p;
}
template struct Finufft_FFT_plan_deleter<float>;
template struct Finufft_FFT_plan_deleter<double>;

// --- FINUFFT_FFT_DEFAULT ---
#if defined(FINUFFT_USE_DUCC0) || defined(FINUFFT_USE_ADMIRAL)
extern "C" const int FINUFFT_FFT_DEFAULT = -1;
#else
extern "C" const int FINUFFT_FFT_DEFAULT = FFTW_ESTIMATE;
#endif

// --- FINUFFT_PLAN_T destructor (needs complete Finufft_FFT_plan type) ---
template<typename TF> FINUFFT_PLAN_T<TF>::~FINUFFT_PLAN_T() {}
template FINUFFT_PLAN_T<float>::~FINUFFT_PLAN_T();
template FINUFFT_PLAN_T<double>::~FINUFFT_PLAN_T();

// --- gridsize_for_fft ---
template<typename TF>
std::vector<int> FINUFFT_PLAN_T<TF>::gridsize_for_fft() const
// Returns grid dims in fftw_plan_many_dft / ducc0 order.
// Converted to class member. Barbone 2/24/26.
{
  if (dim == 1) return {(int)m.nfdim[0]};
  if (dim == 2) return {(int)m.nfdim[1], (int)m.nfdim[0]};
  return {(int)m.nfdim[2], (int)m.nfdim[1], (int)m.nfdim[0]};
}
template std::vector<int> FINUFFT_PLAN_T<float>::gridsize_for_fft() const;
template std::vector<int> FINUFFT_PLAN_T<double>::gridsize_for_fft() const;

// --- do_fft ---
template<typename TF>
void FINUFFT_PLAN_T<TF>::do_fft(TC *fwBatch, int ntrans_actual [[maybe_unused]],
                                bool adjoint) const
// Execute FFT on fwBatch (in-place, batchSize transforms).
// FFTW: ntrans_actual ignored (plan already sized to batchSize).
// DUCC0, admiral: used for partial FFTs.
// Converted to class member. Barbone 2/24/26.
{
#ifdef FINUFFT_USE_DUCC0
  size_t nthreads = std::min<size_t>(MY_OMP_GET_MAX_THREADS(), opts.nthreads);
  const auto ns   = gridsize_for_fft();
  std::vector<size_t> arrdims, axes;
  // ntrans_actual may be smaller than batchSize, which we can use
  // to our advantage with ducc FFT.
  arrdims.push_back(size_t(ntrans_actual));
  arrdims.push_back(size_t(ns[0]));
  axes.push_back(1);
  if (dim >= 2) {
    arrdims.push_back(size_t(ns[1]));
    axes.push_back(2);
  }
  if (dim >= 3) {
    arrdims.push_back(size_t(ns[2]));
    axes.push_back(3);
  }
  // in DUCC0, "forward=true/false" corresponds to an FFT exponent sign of -/+.
  // Analogous to FFTW, transforms are not normalized in either direction.
  bool forward   = (fftSign < 0) != adjoint;
  bool spreading = (type == 1) != adjoint;
  ducc0::vfmav<std::complex<TF>> data(fwBatch, arrdims);
#ifdef FINUFFT_NO_DUCC0_TWEAKS
  ducc0::c2c(data, data, axes, forward, TF(1), nthreads);
#else
  /* When spreading, only the low-frequency parts of the output fine grid are
     going to be used, and when interpolating, the high frequency parts of the
     input fine grid are zero by definition. This can be used to reduce the
     total FFT work for 2D and 3D NUFFTs. One of the FFT axes always has to be
     transformed fully (that's why there is no savings for 1D NUFFTs), for the
     second axis we need to do (roughly) a fraction of 1/oversampling_factor
     of all 1D FFTs, and for the last remaining axis the factor is
     1/oversampling_factor^2. */
  if (dim == 1)        // 1D: no chance for FFT shortcuts
    ducc0::c2c(data, data, axes, forward, TF(1), nthreads);
  else if (dim == 2) { // 2D: do partial FFTs
    if (mstu[0] < 2)   // something is weird, do standard FFT
      ducc0::c2c(data, data, axes, forward, TF(1), nthreads);
    else {
      size_t y_lo = size_t((mstu[0] + 1) / 2);
      size_t y_hi = size_t(ns[1] - mstu[0] / 2);
      // the next line is analogous to the Python statement "sub1 = data[:, :, :y_lo]"
      auto sub1 = ducc0::subarray(data, {{}, {}, {0, y_lo}});
      // the next line is analogous to the Python statement "sub2 = data[:, :, y_hi:]"
      auto sub2 = ducc0::subarray(data, {{}, {}, {y_hi, ducc0::MAXIDX}});
      if (spreading) // spreading, not all parts of the output array are needed
        // do axis 2 in full
        ducc0::c2c(data, data, {2}, forward, TF(1), nthreads);
      // do only parts of axis 1
      ducc0::c2c(sub1, sub1, {1}, forward, TF(1), nthreads);
      ducc0::c2c(sub2, sub2, {1}, forward, TF(1), nthreads);
      if (!spreading) // interpolation, parts of the input array are zero
        // do axis 2 in full
        ducc0::c2c(data, data, {2}, forward, TF(1), nthreads);
    }
  } else {                              // 3D
    if ((mstu[0] < 2) || (mstu[1] < 2)) // something is weird, do standard FFT
      ducc0::c2c(data, data, axes, forward, TF(1), nthreads);
    else {
      size_t z_lo = size_t((mstu[0] + 1) / 2);
      size_t z_hi = size_t(ns[2] - mstu[0] / 2);
      size_t y_lo = size_t((mstu[1] + 1) / 2);
      size_t y_hi = size_t(ns[1] - mstu[1] / 2);
      auto sub1   = ducc0::subarray(data, {{}, {}, {}, {0, z_lo}});
      auto sub2   = ducc0::subarray(data, {{}, {}, {}, {z_hi, ducc0::MAXIDX}});
      auto sub3   = ducc0::subarray(sub1, {{}, {}, {0, y_lo}, {}});
      auto sub4   = ducc0::subarray(sub1, {{}, {}, {y_hi, ducc0::MAXIDX}, {}});
      auto sub5   = ducc0::subarray(sub2, {{}, {}, {0, y_lo}, {}});
      auto sub6   = ducc0::subarray(sub2, {{}, {}, {y_hi, ducc0::MAXIDX}, {}});
      if (spreading) { // spreading, not all parts of the output array are needed
        // do axis 3 in full
        ducc0::c2c(data, data, {3}, forward, TF(1), nthreads);
        // do only parts of axis 2
        ducc0::c2c(sub1, sub1, {2}, forward, TF(1), nthreads);
        ducc0::c2c(sub2, sub2, {2}, forward, TF(1), nthreads);
      }
      // do even smaller parts of axis 1
      ducc0::c2c(sub3, sub3, {1}, forward, TF(1), nthreads);
      ducc0::c2c(sub4, sub4, {1}, forward, TF(1), nthreads);
      ducc0::c2c(sub5, sub5, {1}, forward, TF(1), nthreads);
      ducc0::c2c(sub6, sub6, {1}, forward, TF(1), nthreads);
      if (!spreading) { // interpolation, parts of the input array are zero
        // do only parts of axis 2
        ducc0::c2c(sub1, sub1, {2}, forward, TF(1), nthreads);
        ducc0::c2c(sub2, sub2, {2}, forward, TF(1), nthreads);
        // do axis 3 in full
        ducc0::c2c(data, data, {3}, forward, TF(1), nthreads);
      }
    }
  }
#endif
#elif defined(FINUFFT_USE_ADMIRAL)
  // The same partial FFTs as the DUCC0 path above, as admiral boxes and bands.
  const bool forward   = (fftSign < 0) != adjoint;
  const bool spreading = (type == 1) != adjoint;
  const auto &fp       = *m.fftPlan;
  const auto ns        = gridsize_for_fft();
  std::vector<size_t> lo(dim + 1, 0), hi{size_t(ntrans_actual)};
  for (int n : ns) hi.push_back(size_t(n));
  const auto full = [&](size_t ax) {
    fp.execute(fwBatch, forward, ax, lo, hi);
  };
  if (dim == 1 || mstu[0] < 2 || (dim == 3 && mstu[1] < 2)) { // no shortcut
    for (size_t ax = 1; ax <= size_t(dim); ++ax) full(ax);
  } else if (dim == 2) {
    // axis 1 only on the low [0, y_lo) and high [y_hi, nf) frequencies of axis 2
    const size_t y_lo = size_t((mstu[0] + 1) / 2), y_hi = size_t(ns[1] - mstu[0] / 2);
    auto box         = hi;
    box[2]           = y_lo;
    const auto part1 = [&] {
      fp.execute(fwBatch, forward, 1, lo, box, y_hi, hi[2]);
    };
    if (spreading) {
      full(2);
      part1();
    } else {
      part1();
      full(2);
    }
  } else {
    // axis 2 only on the low and high frequencies of axis 3, axis 1 only on the
    // low and high frequencies of both axes 2 and 3
    const size_t z_lo = size_t((mstu[0] + 1) / 2), z_hi = size_t(ns[2] - mstu[0] / 2);
    const size_t y_lo = size_t((mstu[1] + 1) / 2), y_hi = size_t(ns[1] - mstu[1] / 2);
    auto box2        = hi;
    box2[3]          = z_lo;
    auto box1_hi     = box2;
    box1_hi[2]       = y_lo;
    auto box1_lo     = lo;
    box1_lo[2]       = y_hi;
    const auto part2 = [&] {
      fp.execute(fwBatch, forward, 2, lo, box2, z_hi, hi[3]);
    };
    const auto part1 = [&] {
      fp.execute(fwBatch, forward, 1, lo, box1_hi, z_hi, hi[3]);
      fp.execute(fwBatch, forward, 1, box1_lo, box2, z_hi, hi[3]);
    };
    if (spreading) {
      full(3);
      part2();
      part1();
    } else {
      part1();
      part2();
      full(3);
    }
  }
#else // FFTW path: ntrans_actual ignored (plan already sized to batchSize)
  if (adjoint)
    m.fftPlan->execute_adjoint(fwBatch);
  else
    m.fftPlan->execute(fwBatch);
#endif
}
template void FINUFFT_PLAN_T<float>::do_fft(std::complex<float> *, int, bool) const;
template void FINUFFT_PLAN_T<double>::do_fft(std::complex<double> *, int, bool) const;

// --- create_fft_plan ---
// Allocates the fftPlan unique_ptr; needs complete Finufft_FFT_plan type.
// Called from the constructor in makeplan.hpp.
template<typename TF> void FINUFFT_PLAN_T<TF>::create_fft_plan() {
  m.fftPlan.reset(new Finufft_FFT_plan<TF>(opts.fftw_lock_fun, opts.fftw_unlock_fun,
                                           opts.fftw_lock_data));
}
template void FINUFFT_PLAN_T<float>::create_fft_plan();
template void FINUFFT_PLAN_T<double>::create_fft_plan();

// --- init_grid_kerFT_FFT ---
// Helper to initialize spreader, phiHat (Fourier series), and FFT plan.
// Used by constructor (when upsampfac given) and setpts (when upsampfac deferred).
// Throws finufft::exception on error.
// Moved from makeplan.hpp to fft.cpp so the complete Finufft_FFT_plan
// type is available without exposing the FFT implementation.
template<typename TF> void FINUFFT_PLAN_T<TF>::init_grid_kerFT_FFT() {
  using namespace finufft::utils;
  CNTime timer{};
  m.spopts.spread_direction = type;
  constexpr TF EPSILON      = std::numeric_limits<TF>::epsilon();

  if (opts.spreadinterponly) { // (unusual case of no NUFFT, just report)
    // spreadinterp grid will simply be the user's "mode" grid...
    for (int idim = 0; idim < dim; ++idim) m.nfdim[idim] = mstu[idim];

    if (opts.debug) { // "long long" here is to avoid warnings with printf...
      printf("[%s] %dd spreadinterponly(dir=%d): (ms,mt,mu)=(%lld,%lld,%lld)"
             "\n               ntrans=%d nthr=%d batchSize=%d kernel width ns=%d\n",
             __func__, dim, type, (long long)mstu[0], (long long)mstu[1],
             (long long)mstu[2], ntrans, opts.nthreads, batchSize, m.spopts.nspread);
    }

  } else {               // ..... usual NUFFT: eval Fourier series, alloc workspace .....

    if (opts.showwarn) { // user warn round-off error (due to prob condition #)...
      for (int idim = 0; idim < dim; ++idim)
        if (EPSILON * mstu[idim] > 1.0)
          fprintf(stderr,
                  "%s warning: rounding err (due to cond # of prob) eps_mach*N%d = %.3g "
                  "> 1 !\n",
                  __func__, idim, (double)(EPSILON * mstu[idim]));
    }

    // determine fine grid sizes, sanity check, then alloc...
    for (int idim = 0; idim < dim; ++idim) {
      set_nf_type12(mstu[idim], &m.nfdim[idim]);    // throws if nf too big
      m.phiHat[idim].resize(m.nfdim[idim] / 2 + 1); // alloc fseries
    }

    if (opts.debug) { // "long long" here is to avoid warnings with printf...
      printf("[%s] %dd%d: (ms,mt,mu)=(%lld,%lld,%lld) "
             "(nf1,nf2,nf3)=(%lld,%lld,%lld)\n               ntrans=%d nthr=%d "
             "batchSize=%d\n",
             __func__, dim, type, (long long)mstu[0], (long long)mstu[1],
             (long long)mstu[2], (long long)m.nfdim[0], (long long)m.nfdim[1],
             (long long)m.nfdim[2], ntrans, opts.nthreads, batchSize);
    }

    // STEP 0: get Fourier coeffs of spreading kernel along each fine grid dim
    timer.restart();
    for (int idim = 0; idim < dim; ++idim)
      onedim_fseries_kernel(m.nfdim[idim], m.phiHat[idim]);
    if (opts.debug)
      printf("[%s] kernel fser (ns=%d):\t\t%.3g s\n", __func__, m.spopts.nspread,
             timer.elapsedsec());

    if (nf() * batchSize > MAX_NF) {
      fprintf(stderr,
              "[%s] fwBatch would be bigger than MAX_NF, not attempting memory "
              "allocation!\n",
              __func__);
      throw finufft::exception(FINUFFT_ERR_MAXNALLOC);
    }

    timer.restart();
    int nthr_fft  = opts.nthreads;
    const auto ns = gridsize_for_fft();
    m.fftPlan->plan(ns, batchSize, fftSign, opts.fftw, nthr_fft);
    if (opts.debug)
      printf("[%s] FFT plan (mode %d, nthr=%d):\t%.3g s\n", __func__, opts.fftw, nthr_fft,
             timer.elapsedsec());
  }
}
template void FINUFFT_PLAN_T<float>::init_grid_kerFT_FFT();
template void FINUFFT_PLAN_T<double>::init_grid_kerFT_FFT();

// --- fftw global cleanup utilities ---
void finufft_fft_forget_wisdom() {
  Finufft_FFT_plan<float>::forget_wisdom();
  Finufft_FFT_plan<double>::forget_wisdom();
}
void finufft_fft_cleanup() {
  Finufft_FFT_plan<float>::cleanup();
  Finufft_FFT_plan<double>::cleanup();
}
void finufft_fft_cleanup_threads() {
  Finufft_FFT_plan<float>::cleanup_threads();
  Finufft_FFT_plan<double>::cleanup_threads();
}
