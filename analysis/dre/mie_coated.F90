! Extinction, scattering and asymmetry of a homogeneous or coated sphere, with the
! logarithmic-derivative recursion of Yang (2003, Appl. Opt. 42, 1710), which is stable for
! large and absorbing particles. Refractive indices are n + ik with k >= 0.
module mie_coated
   implicit none
   integer, parameter :: dp = kind(1.0d0)
   integer, parameter :: NX = 6000
contains

   ! xc, xt: size parameters of the core and the whole particle; xc = 0: homogeneous (index ms)
   subroutine mie_cs(xc, xt, mc, ms, qext, qsca, g)
      real(dp), intent(in) :: xc, xt
      complex(dp), intent(in) :: mc, ms
      real(dp), intent(out) :: qext, qsca, g
      complex(dp) :: d1c(0:NX), d1i(0:NX), d1o(0:NX), d3i, d3o, pzi, pzo, d3i0, d3o0
      complex(dp) :: ha, hb, g1, g2, q, zc, zi, zo, an, bn, an1, bn1, t, zeta, zeta1, zeta2
      real(dp) :: psi, psi1, psi2, chi, chi1, chi2, rn, r2, gs
      integer :: n, nmax
      logical :: coat

      coat = xc > 0.0_dp
      nmax = int(xt + 4.05_dp*xt**(1.0_dp/3.0_dp) + 2.0_dp)
      if (nmax + int(abs(ms)*xt) + 20 > NX) stop 'mie_cs: particle too large'
      zo = ms * xt
      call logder(zo, nmax, d1o)
      if (coat) then
         zc = mc * xc
         zi = ms * xc
         call logder(zc, nmax, d1c)
         call logder(zi, nmax, d1i)
         r2 = (xc/xt)**2
         d3i0 = (0.0_dp, 1.0_dp)
         d3o0 = (0.0_dp, 1.0_dp)
         pzi = 0.5_dp * (1.0_dp - exp(cmplx(0.0_dp, 2.0_dp, dp)*zi))
         pzo = 0.5_dp * (1.0_dp - exp(cmplx(0.0_dp, 2.0_dp, dp)*zo))
         ! Q_0 = [psi_0/zeta_0](zi) / [psi_0/zeta_0](zo), with psi_0/zeta_0 = (1 - e^(-2iz))/2
         q = exp(-2.0_dp*(aimag(zo) - aimag(zi))) &
             * (exp(cmplx(0.0_dp, -2.0_dp*real(zi), dp)) - exp(-2.0_dp*aimag(zi))) &
             / (exp(cmplx(0.0_dp, -2.0_dp*real(zo), dp)) - exp(-2.0_dp*aimag(zo)))
      end if
      psi2 = cos(xt); psi1 = sin(xt)
      chi2 = -sin(xt); chi1 = cos(xt)
      zeta1 = cmplx(psi1, -chi1, dp)
      qext = 0; qsca = 0; gs = 0
      an1 = 0; bn1 = 0
      do n = 1, nmax
         rn = n
         psi = (2*rn - 1)*psi1/xt - psi2
         chi = (2*rn - 1)*chi1/xt - chi2
         zeta = cmplx(psi, -chi, dp)
         if (coat) then
            pzi = pzi * (rn/zi - d1i(n-1)) * (rn/zi - d3i0)
            pzo = pzo * (rn/zo - d1o(n-1)) * (rn/zo - d3o0)
            d3i = d1i(n) + (0.0_dp, 1.0_dp)/pzi
            d3o = d1o(n) + (0.0_dp, 1.0_dp)/pzo
            q = q * r2 * ((zo*d1o(n) + rn) * (rn - zo*d3o0)) / ((zi*d1i(n) + rn) * (rn - zi*d3i0))
            g1 = ms*d1c(n) - mc*d1i(n)
            g2 = ms*d1c(n) - mc*d3i
            ha = (g2*d1o(n) - q*g1*d3o) / (g2 - q*g1)
            g1 = mc*d1c(n) - ms*d1i(n)
            g2 = mc*d1c(n) - ms*d3i
            hb = (g2*d1o(n) - q*g1*d3o) / (g2 - q*g1)
            d3i0 = d3i
            d3o0 = d3o
         else
            ha = d1o(n)
            hb = d1o(n)
         end if
         t = ha/ms + rn/xt
         an = (t*psi - psi1) / (t*zeta - zeta1)
         t = hb*ms + rn/xt
         bn = (t*psi - psi1) / (t*zeta - zeta1)
         qext = qext + (2*rn + 1)*real(an + bn)
         qsca = qsca + (2*rn + 1)*(abs(an)**2 + abs(bn)**2)
         gs = gs + (2*rn + 1)/(rn*(rn + 1))*real(an*conjg(bn))
         if (n > 1) gs = gs + (rn - 1)*(rn + 1)/rn*real(an1*conjg(an) + bn1*conjg(bn))
         an1 = an; bn1 = bn
         psi2 = psi1; psi1 = psi
         chi2 = chi1; chi1 = chi
         zeta1 = zeta
      end do
      g = 2.0_dp*gs/max(qsca, 1.0e-300_dp)
      qext = 2.0_dp/xt**2*qext
      qsca = 2.0_dp/xt**2*qsca
   end subroutine mie_cs

   subroutine logder(z, nmax, d)
      complex(dp), intent(in) :: z
      integer, intent(in) :: nmax
      complex(dp), intent(out) :: d(0:NX)
      complex(dp) :: c
      integer :: n, n0
      n0 = max(nmax, int(abs(z))) + 16
      c = 0
      do n = n0, 1, -1
         if (n <= nmax) d(n) = c
         c = n/z - 1.0_dp/(c + n/z)
      end do
      d(0) = c
   end subroutine logder
end module mie_coated
