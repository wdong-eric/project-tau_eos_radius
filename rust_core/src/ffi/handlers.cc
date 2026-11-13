// JAX typed-FFI adapter for psrspin_whiten.
//
// This file is the only component that knows both layouts: XLA buffers
// (dtype + shape + data pointer) and the stable C ABI in psrspin_core.h.
// Numerical work and semantic validation stay in Rust.

#include "psrspin_core.h"

#include "xla/ffi/api/ffi.h"

#include <cstddef>
#include <cstdint>
#include <exception>

namespace xla_ffi = xla::ffi;

namespace
{

  // XLA checks dtype and rank while decoding, before the handler runs.
  using Counts = xla_ffi::Buffer<xla_ffi::S64, 1>;
  using F64R0 = xla_ffi::Buffer<xla_ffi::F64, 0>;
  using F64R1 = xla_ffi::Buffer<xla_ffi::F64, 1>;
  using F64R2 = xla_ffi::Buffer<xla_ffi::F64, 2>;
  using F64R3 = xla_ffi::Buffer<xla_ffi::F64, 3>;

  template <std::size_t Rank>
  F64InputBuffer BorrowInput(xla_ffi::Buffer<xla_ffi::F64, Rank> buffer)
  {
    return F64InputBuffer{buffer.typed_data(), buffer.element_count()};
  }

  template <std::size_t Rank>
  F64OutputBuffer BorrowOutput(xla_ffi::Buffer<xla_ffi::F64, Rank> buffer)
  {
    return F64OutputBuffer{buffer.typed_data(), buffer.element_count()};
  }

  xla_ffi::Error Whitening(Counts counts, F64R1 x0, F64R2 p0, F64R3 f, F64R3 q,
                           F64R2 b, F64R2 y, F64R3 h, F64R3 r, F64R3 design,
                           xla_ffi::Result<F64R2> z_out,
                           xla_ffi::Result<F64R3> g_out,
                           xla_ffi::Result<F64R0> logdet_out)
  {
    try
    {
      const int64_t e = counts.dimensions()[0];
      const int64_t m = y.dimensions()[1];
      const int64_t d = design.dimensions()[2];
      if (y.dimensions()[0] != e || design.dimensions()[0] != e ||
          design.dimensions()[1] != m)
      {
        return xla_ffi::Error::InvalidArgument(
            "counts, y and design disagree on (epochs, channels)");
      }
      // Rust validates flattened buffer lengths and observation counts.

      double logdet = 0.0;
      char message[1024] = {};
      const WhiteningStatus status = psrspin_whiten(
          static_cast<size_t>(m), static_cast<size_t>(d),
          I64InputBuffer{counts.typed_data(), static_cast<size_t>(e)},
          BorrowInput(x0), BorrowInput(p0), BorrowInput(f), BorrowInput(q),
          BorrowInput(b), BorrowInput(y), BorrowInput(h), BorrowInput(r),
          BorrowInput(design), BorrowOutput(*z_out), BorrowOutput(*g_out),
          &logdet, ErrorBuffer{message, sizeof(message)});
      if (status != WhiteningStatus_Success)
      {
        return status == WhiteningStatus_InvalidInput
                   ? xla_ffi::Error::InvalidArgument(message)
                   : xla_ffi::Error::Internal(message);
      }

      logdet_out->typed_data()[0] = logdet;
      return xla_ffi::Error::Success();
    }
    catch (const std::exception &error)
    {
      return xla_ffi::Error::Internal(error.what());
    }
    catch (...)
    {
      return xla_ffi::Error::Internal(
          "unknown C++ exception in whitening handler");
    }
  }

  xla_ffi::Error WhiteningPullback(
      Counts counts, F64R1 x0, F64R2 p0, F64R3 f, F64R3 q, F64R2 b, F64R2 y,
      F64R3 h, F64R3 r, F64R3 design, F64R2 z_bar, F64R3 g_bar, F64R0 logdet_bar,
      xla_ffi::Result<F64R1> x0_bar_out, xla_ffi::Result<F64R2> p0_bar_out,
      xla_ffi::Result<F64R3> f_bar_out, xla_ffi::Result<F64R3> q_bar_out,
      xla_ffi::Result<F64R2> b_bar_out, xla_ffi::Result<F64R2> y_bar_out,
      xla_ffi::Result<F64R3> h_bar_out, xla_ffi::Result<F64R3> r_bar_out,
      xla_ffi::Result<F64R3> design_bar_out)
  {
    try
    {
      const int64_t e = counts.dimensions()[0];
      const int64_t m = y.dimensions()[1];
      const int64_t d = design.dimensions()[2];
      if (y.dimensions()[0] != e || design.dimensions()[0] != e ||
          design.dimensions()[1] != m)
      {
        return xla_ffi::Error::InvalidArgument(
            "counts, y and design disagree on (epochs, channels)");
      }
      // Rust validates flattened buffer lengths and observation counts.

      char message[1024] = {};
      const WhiteningStatus status = psrspin_whiten_pullback(
          static_cast<size_t>(m), static_cast<size_t>(d),
          I64InputBuffer{counts.typed_data(), static_cast<size_t>(e)},
          BorrowInput(x0), BorrowInput(p0), BorrowInput(f), BorrowInput(q),
          BorrowInput(b), BorrowInput(y), BorrowInput(h), BorrowInput(r),
          BorrowInput(design), BorrowInput(z_bar), BorrowInput(g_bar),
          logdet_bar.typed_data()[0], BorrowOutput(*x0_bar_out),
          BorrowOutput(*p0_bar_out), BorrowOutput(*f_bar_out),
          BorrowOutput(*q_bar_out), BorrowOutput(*b_bar_out),
          BorrowOutput(*y_bar_out), BorrowOutput(*h_bar_out),
          BorrowOutput(*r_bar_out), BorrowOutput(*design_bar_out),
          ErrorBuffer{message, sizeof(message)});
      if (status != WhiteningStatus_Success)
      {
        return status == WhiteningStatus_InvalidInput
                   ? xla_ffi::Error::InvalidArgument(message)
                   : xla_ffi::Error::Internal(message);
      }
      return xla_ffi::Error::Success();
    }
    catch (const std::exception &error)
    {
      return xla_ffi::Error::Internal(error.what());
    }
    catch (...)
    {
      return xla_ffi::Error::Internal(
          "unknown C++ exception in whitening pullback handler");
    }
  }

} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(psrspin_whiten_ffi, Whitening);

extern "C" void *psrspin_whiten_ffi_address()
{
  return reinterpret_cast<void *>(&psrspin_whiten_ffi);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(psrspin_whiten_pullback_ffi, WhiteningPullback);

extern "C" void *psrspin_whiten_pullback_ffi_address()
{
  return reinterpret_cast<void *>(&psrspin_whiten_pullback_ffi);
}
