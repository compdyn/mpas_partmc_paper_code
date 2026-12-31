! Instantaneous clear-sky shortwave direct radiative effect (DRE) of the aerosol in one
! MPAS-PartMC particle snapshot: net flux with the aerosol less net flux without it, averaged
! over the day with the particles and the atmosphere held fixed.
!
! Optics: every computational particle is a coated sphere, black carbon as the core and all
! other species and the particle's water mixed by volume in the shell. Radiation: the host's
! RRTMG_SW (14 bands, two-stream), one layer added above the model top.
!
! Mixing treatments, all with the same number, dry particle volumes and box totals of every
! species and of water:
!   1 resolved      each particle's own composition
!   2 uniform       every particle in the box has the box's mean composition
!   3 uniform2      the same, separately for dry diameters below and above DCUT (1 um)
!   4 uniform3      the same, separately for dry diameters below DCUT1 (0.1 um), DCUT1 to DCUT, and above DCUT
!
! Usage: dre HOST.nc TIMEIDX DAY_OF_YEAR AERO_DATA RRTMG_DIR OUT.txt PARTICLE_FILE...
!   HOST.nc: areaCell, indexToCellID, latCell, xland, and snow and xice if present
!   RRTMG_DIR: directory with RRTMG_SW_DATA.DBL and the OZONE tables
program dre
   use netcdf
   use mie_coated
   use mpas_derived_types, only : dm_info
   use mpas_atmphys_rrtmg_swinit, only : rrtmg_initsw_forMPAS
   use rrtmg_sw_rad, only : rrtmg_sw
   use parrrsw, only : nbndsw, ngptsw, naerec
   implicit none

   integer, parameter :: NW = nbndsw + 1          ! RRTMG bands 16-29, then 0.55 um
   integer, parameter :: NV = 4, NH = 6
   real(dp), parameter :: PI = acos(-1.0_dp), GRAV = 9.80616_dp, RD = 287.0_dp, DCUT = 1.0e-6_dp, DCUT1 = 1.0e-7_dp
   ! representative wavelengths (um)
   real(dp), parameter :: wl(NW) = [3.46_dp, 2.79_dp, 2.325_dp, 2.046_dp, 1.784_dp, 1.4625_dp, 1.271_dp, &
      1.0101_dp, 0.7016_dp, 0.5332_dp, 0.3966_dp, 0.3040_dp, 0.2316_dp, 8.02_dp, 0.55_dp]
   ! refractive indices by wavelength (band averages for the 14 RRTMG bands, then 0.55 um); groups:
   ! 1 inorganic salts and MSA: ammonium sulfate of Toon et al. (1976), tabulated by Shettle (1987),
   !   averaged over each band; 2 sea salt (Na, Cl): CESM2 ssam_rrtmg_c100508 (OPAC, Shettle and
   !   Fenn 1979); 3 organics: real part of CESM2 ocphi_rrtmg_c100508 (OPAC water soluble) with
   !   k = 0 (no brown carbon); 4 dust and other inorganic (OIN, Ca, CO3): CESM2
   !   dust_aeronet_rrtmg_c141106 (Albani et al. 2014); 5 BC: Bond and Bergstrom (2006); 6 water:
   !   CESM2 water_refindex_rrtmg_c080910 (Hale and Querry 1973). At 0.55 um the CESM2 groups take
   !   their 0.44-0.625 um band value.
   real(dp), parameter :: ri_n(NW,6) = reshape([ &
      1.557_dp,1.377_dp,1.453_dp,1.468_dp,1.48_dp,1.493_dp,1.501_dp,1.512_dp, &
      1.52_dp,1.531_dp,1.54_dp,1.542_dp,1.55_dp,1.629_dp,1.53_dp, &
      1.48_dp,1.534_dp,1.437_dp,1.448_dp,1.45_dp,1.462_dp,1.469_dp,1.47_dp, &
      1.49_dp,1.5_dp,1.501_dp,1.51_dp,1.51_dp,1.408_dp,1.5_dp, &
      1.443_dp,1.42_dp,1.42_dp,1.42_dp,1.463_dp,1.51_dp,1.51_dp,1.52_dp,1.53_dp,1.53_dp,1.53_dp,1.53_dp,1.53_dp,1.124_dp,1.53_dp, &
      1.51_dp,1.52_dp,1.54_dp,1.56_dp,1.56_dp,1.56_dp,1.56_dp,1.56_dp,1.56_dp,1.56_dp,1.56_dp,1.56_dp,1.56_dp,1.18_dp,1.56_dp, &
      1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp,1.95_dp, &
      1.408_dp,1.324_dp,1.277_dp,1.302_dp,1.312_dp,1.321_dp,1.323_dp,1.327_dp, &
      1.331_dp,1.334_dp,1.34_dp,1.349_dp,1.362_dp,1.291_dp,1.333_dp], &
      [NW,6])
   real(dp), parameter :: ri_k(NW,6) = reshape([ &
      0.13_dp,0.029_dp,0.00077_dp,0.00094_dp,0.00014_dp,5e-5_dp,1.3e-5_dp,2.3e-6_dp, &
      1.1e-7_dp,1e-7_dp,1e-7_dp,1e-7_dp,1e-7_dp,0.21_dp,1e-7_dp, &
      0.00176_dp,0.00746_dp,0.00295_dp,0.00128_dp,0.000794_dp,0.000538_dp,0.000375_dp,0.00015_dp, &
      2.28e-7_dp,1.18e-8_dp,7.02e-8_dp,1.87e-6_dp,5e-6_dp,0.0158_dp,1.18e-8_dp, &
      0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp,0.0_dp, &
      0.0184_dp,0.0284_dp,0.00736_dp,0.0007_dp,0.0007_dp,0.000771_dp,0.00087_dp,0.001_dp, &
      0.00125_dp,0.00195_dp,0.00415_dp,0.0055_dp,0.0055_dp,0.101_dp,0.00195_dp, &
      0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp,0.79_dp, &
      0.0142_dp,0.158_dp,0.0015_dp,0.00116_dp,0.00024_dp,0.00017_dp,2.4e-5_dp,3.1e-6_dp, &
      3.7e-8_dp,1.6e-9_dp,2.5e-9_dp,1.5e-8_dp,3.35e-8_dp,0.0344_dp,1.96e-9_dp], &
      [NW,6])
   real(dp), parameter :: gx(NH) = [-0.932469514203152_dp, -0.661209386466265_dp, -0.238619186083197_dp, &
      0.238619186083197_dp, 0.661209386466265_dp, 0.932469514203152_dp]
   real(dp), parameter :: gw(NH) = [0.171324492379170_dp, 0.360761573048139_dp, 0.467913934572691_dp, &
      0.467913934572691_dp, 0.360761573048139_dp, 0.171324492379170_dp]

   character(len=512) :: arg, host, aero, dir, outf
   integer :: tidx, nc, vid, ncellh, ifile, nfile, doy, u, nspec, i, j
   integer, allocatable :: gid(:), host_of(:), igrp(:)
   real(dp), allocatable :: area(:), xland(:), snow(:), xice(:), albh(:), dens(:)
   real(dp) :: ozlat(64), ozp(59), oz(59,64), decl, scon, t
   type(dm_info) :: dminfo
   character(len=8), allocatable :: sname(:)

   integer :: ncell, npart, ncol, ic
   integer, allocatable :: c_id(:), c_lev(:), c_np(:), c_start(:), colid(:), cellof(:,:)
   real(dp), allocatable :: c_lat(:), c_vol(:), c_t(:), c_p(:), c_qv(:), c_rho(:), pm(:,:), pw(:)
   real(dp), allocatable :: ext(:,:,:), sca(:,:,:), asy(:,:,:)
   real(dp), allocatable :: res(:,:)
   integer :: nlev, dimid
   character(len=512) :: cwd0
   real(dp) :: btot(2,NV) = 0      ! extinction and absorption at 0.55 um times volume, all boxes (m2)
   integer, parameter :: NRES = 5 + 6*NV          ! see the header line of the output

   call get_command_argument(1, host)
   call get_command_argument(2, arg); read(arg,*) tidx
   call get_command_argument(3, arg); read(arg,*) doy
   call get_command_argument(4, aero)
   call get_command_argument(5, dir)
   call get_command_argument(6, outf)
   nfile = command_argument_count() - 6
   call get_environment_variable('PWD', cwd0)

   ! --- host fields
   call ck(nf90_open(trim(host), NF90_NOWRITE, nc))
   call ck(nf90_inq_dimid(nc, 'nCells', dimid))
   call ck(nf90_inquire_dimension(nc, dimid, len=ncellh))
   allocate(gid(ncellh), area(ncellh), xland(ncellh), snow(ncellh), xice(ncellh), albh(ncellh))
   call ck(nf90_inq_varid(nc, 'indexToCellID', vid)); call ck(nf90_get_var(nc, vid, gid))
   call ck(nf90_inq_varid(nc, 'areaCell', vid)); call ck(nf90_get_var(nc, vid, area))
   call get_t('landmask', xland, -1.0_dp)        ! 1 land, 0 water
   if (xland(1) < 0) then
      call get_t('xland', xland, 2.0_dp)         ! 1 land, 2 water
   else
      xland = 2.0_dp - xland
   end if
   call get_t('sfc_albedo', albh, -1.0_dp)
   call get_t('snow', snow, 0.0_dp)
   call get_t('xice', xice, 0.0_dp)
   call ck(nf90_close(nc))
   allocate(host_of(maxval(gid))); host_of = 0
   do i = 1, ncellh
      host_of(gid(i)) = i
   end do

   ! --- species densities and optical groups
   allocate(sname(100), dens(100)); nspec = 0
   open(newunit=u, file=trim(aero), status='old')
   do
      read(u, '(a)', iostat=i) arg
      if (i /= 0) exit
      if (arg(1:1) == '#' .or. len_trim(arg) == 0) cycle
      nspec = nspec + 1
      read(arg,*) sname(nspec), dens(nspec)
   end do
   close(u)
   allocate(igrp(nspec))
   do i = 1, nspec
      select case (trim(sname(i)))
      case ('SO4','NO3','NH4','MSA'); igrp(i) = 1
      case ('Na','Cl'); igrp(i) = 2
      case ('OIN','Ca','CO3'); igrp(i) = 4
      case ('BC'); igrp(i) = 5
      case ('H2O'); igrp(i) = 6
      case default; igrp(i) = 3
      end select
   end do

   ! --- radiation set-up: RRTMG tables (read from the current directory), ozone climatology, sun
   if (chdir_c(trim(dir)) /= 0) stop 'cannot enter the RRTMG directory'
   call rrtmg_initsw_forMPAS(dminfo)
   call read_ozone()
   if (chdir_c(trim(cwd0)) /= 0) stop 'cannot return'
   t = 2*PI*(doy - 1)/365.0_dp
   decl = 0.006918_dp - 0.399912_dp*cos(t) + 0.070257_dp*sin(t) - 0.006758_dp*cos(2*t) &
          + 0.000907_dp*sin(2*t) - 0.002697_dp*cos(3*t) + 0.00148_dp*sin(3*t)
   scon = 1361.0_dp*(1.00011_dp + 0.034221_dp*cos(t) + 0.00128_dp*sin(t) + 0.000719_dp*cos(2*t) &
          + 0.000077_dp*sin(2*t))

   open(newunit=u, file=trim(outf), status='replace')
   write(u,'(a)') '# cell_id lat_deg area_m2 | for each mixing treatment (resolved, uniform, uniform2, uniform3): ' &
      // 'AOD550 AAOD550 fineAOD550 toaDRE sfcDRE (W/m2, daily mean, clear sky) scattering_only_toaDRE | net TOA and surface flux without aerosol'
   do ifile = 1, nfile
      call get_command_argument(6 + ifile, arg)
      call one_file(trim(arg))
   end do
   close(u)
   print '(a,4es14.6)', 'box totals at 0.55 um (m2), resolved, uniform, uniform2, uniform3: extinction', btot(1,:)
   print '(a,4es14.6,a,3f8.2)', '  absorption', btot(2,:), '  uniform, uniform2 and uniform3 less resolved (%)', &
      100*(btot(2,2:4)/btot(2,1) - 1)

contains

   subroutine one_file(f)
      character(len=*), intent(in) :: f
      character(len=16) :: names(100)
      integer :: kk, nsub
      real(dp) :: rh
      call ck(nf90_open(f, NF90_NOWRITE, nc))
      call ck(nf90_inq_dimid(nc, 'cell', dimid)); call ck(nf90_inquire_dimension(nc, dimid, len=ncell))
      call ck(nf90_inq_dimid(nc, 'particle', dimid)); call ck(nf90_inquire_dimension(nc, dimid, len=npart))
      allocate(c_id(ncell), c_lev(ncell), c_np(ncell), c_start(ncell), c_lat(ncell), c_vol(ncell), c_t(ncell), &
               c_p(ncell), c_qv(ncell), c_rho(ncell), pm(nspec,npart), pw(npart))
      call geti('cell_id', c_id); call geti('level', c_lev); call geti('n_part', c_np)
      c_start(1) = 0
      do kk = 2, ncell
         c_start(kk) = c_start(kk-1) + c_np(kk-1)
      end do
      call getr('lat', c_lat); call getr('volume', c_vol); call getr('temperature', c_t); call getr('pressure', c_p)
      call getr('qv', c_qv); call getr('dry_air_density', c_rho)
      if (nf90_inq_varid(nc, 'part_num_conc', vid) == NF90_NOERR) then
         call getr('part_num_conc', pw)
      else      ! older files: one weight per box
         call getr('num_conc_per_part', c_vol)
         do kk = 1, ncell
            pw(c_start(kk)+1:c_start(kk)+c_np(kk)) = c_vol(kk)
         end do
         call getr('volume', c_vol)
      end if
      ! check of the radiation set-up with idealized dry runs: impose a relative humidity below 150 hPa
      call get_environment_variable('DRE_TEST_RH', arg)
      if (len_trim(arg) > 0) then
         read(arg,*) rh
         where (c_p > 15000.0_dp) c_qv = min(0.03_dp, rh*0.622_dp*611.2_dp &
            *exp(17.67_dp*(c_t - 273.15_dp)/(c_t - 29.65_dp))/c_p)
      end if
      call ck(nf90_inq_varid(nc, 'part_mass', vid)); call ck(nf90_get_var(nc, vid, pm))
      arg = ''
      call ck(nf90_get_att(nc, NF90_GLOBAL, 'species', arg))
      read(arg,*) names(1:nspec)
      ! DRE_SUBSAMPLE=n: keep n particles of each box at random and scale up their number
      call get_environment_variable('DRE_SUBSAMPLE', arg)
      if (len_trim(arg) > 0) then
         read(arg,*) nsub
         do kk = 1, ncell
            if (c_np(kk) <= nsub) cycle
            do j = 1, nsub
               call random_number(rh)
               i = c_start(kk) + j + int(rh*(c_np(kk) - j + 1))
               call swap_particles(c_start(kk) + j, i)
            end do
            pw(c_start(kk)+1:c_start(kk)+nsub) = pw(c_start(kk)+1:c_start(kk)+nsub)*c_np(kk)/nsub
            c_np(kk) = nsub
         end do
      end if
      do kk = 1, nspec
         if (trim(names(kk)) /= trim(sname(kk))) stop 'species of the snapshot and the aero data differ'
      end do
      call ck(nf90_close(nc))

      allocate(ext(NW,NV+1,ncell), sca(NW,NV+1,ncell), asy(NW,NV+1,ncell))
      !$omp parallel do schedule(dynamic,16)
      do ic = 1, ncell
         call box_optics(ic)
      end do
      !$omp end parallel do

      do ic = 1, ncell
         btot(1,:) = btot(1,:) + ext(NW,1:NV,ic)*c_vol(ic)
         btot(2,:) = btot(2,:) + (ext(NW,1:NV,ic) - sca(NW,1:NV,ic))*c_vol(ic)
      end do

      ! columns
      nlev = maxval(c_lev)
      allocate(cellof(nlev, ncell), colid(ncell)); cellof = 0; ncol = 0
      do ic = 1, ncell
         j = 0
         if (ncol > 0) then
            if (colid(ncol) == c_id(ic)) j = ncol
         end if
         if (j == 0) then
            ncol = ncol + 1; j = ncol; colid(j) = c_id(ic)
         end if
         cellof(c_lev(ic), j) = ic
      end do
      allocate(res(NRES, ncol))
      !$omp parallel do schedule(dynamic,4)
      do i = 1, ncol
         if (all(cellof(:,i) > 0)) call column(i)
      end do
      !$omp end parallel do
      do i = 1, ncol
         if (all(cellof(:,i) > 0)) write(u,'(i8,f10.4,es14.6,30es13.5)') colid(i), res(2,i), res(3,i), res(4:,i)
      end do
      deallocate(c_id, c_lev, c_np, c_start, c_lat, c_vol, c_t, c_p, c_qv, c_rho, pm, pw, ext, sca, asy, cellof, colid, res)
   end subroutine one_file

   subroutine swap_particles(a, b)
      integer, intent(in) :: a, b
      real(dp) :: t(nspec), w
      t = pm(:,a); pm(:,a) = pm(:,b); pm(:,b) = t
      w = pw(a); pw(a) = pw(b); pw(b) = w
   end subroutine swap_particles

   ! extinction and scattering (1/m) and asymmetry of one box for each treatment; the extra
   ! slot NV+1 holds the resolved particles below DCUT
   subroutine box_optics(ib)
      integer, intent(in) :: ib
      integer :: p, p0, p1, iv, iw, b
      real(dp) :: v(6), vd, ds, tot(6,3), td(3), dd, f(6), bx, sx, gg, geo, dw, dc, qe, qs, shell
      complex(dp) :: ms, mc
      logical :: small
      ext(:,:,ib) = 0; sca(:,:,ib) = 0; asy(:,:,ib) = 0
      if (c_np(ib) == 0) return
      p0 = c_start(ib) + 1; p1 = c_start(ib) + c_np(ib)
      tot = 0; td = 0
      do p = p0, p1
         call vols(p, v, vd)
         dd = (6*vd/PI)**(1.0_dp/3)
         b = merge(1, merge(2, 3, dd < DCUT), dd < DCUT1)
         tot(:,b) = tot(:,b) + pw(p)*v; td(b) = td(b) + pw(p)*vd
      end do
      do p = p0, p1
         call vols(p, v, vd)
         if (vd <= 0) cycle
         dd = (6*vd/PI)**(1.0_dp/3)
         small = dd < DCUT
         b = merge(1, merge(2, 3, small), dd < DCUT1)
         do iv = 1, NV
            if (iv == 1) f = v
            if (iv == 2) f = sum(tot, 2)*(vd/sum(td))
            if (iv == 3 .and. small) f = (tot(:,1) + tot(:,2))*(vd/(td(1) + td(2)))
            if (iv == 3 .and. .not. small) f = tot(:,3)*(vd/td(3))
            if (iv == 4) f = tot(:,b)*(vd/td(b))
            dw = (6*sum(f)/PI)**(1.0_dp/3)
            shell = sum(f) - f(5)
            geo = 0.25_dp*PI*dw**2*pw(p)
            do iw = 1, NW
               mc = cmplx(ri_n(iw,5), ri_k(iw,5), dp)
               ds = PI*1.0e6_dp/wl(iw)
               if (shell < 1.0e-6_dp*f(5)) then
                  call mie_cs(0.0_dp, ds*dw, mc, mc, qe, qs, gg)
               else
                  ms = cmplx((sum(f*ri_n(iw,:)) - f(5)*ri_n(iw,5))/shell, (sum(f*ri_k(iw,:)) - f(5)*ri_k(iw,5))/shell, dp)
                  dc = 0
                  if (f(5) > 1.0e-9_dp*shell) dc = (6*f(5)/PI)**(1.0_dp/3)
                  call mie_cs(ds*dc, ds*dw, mc, ms, qe, qs, gg)
               end if
               bx = geo*qe; sx = geo*qs
               ext(iw,iv,ib) = ext(iw,iv,ib) + bx
               sca(iw,iv,ib) = sca(iw,iv,ib) + sx
               asy(iw,iv,ib) = asy(iw,iv,ib) + sx*gg
               if (iv == 1 .and. small) ext(iw,NV+1,ib) = ext(iw,NV+1,ib) + bx
            end do
         end do
      end do
      where (sca(:,1:NV,ib) > 0) asy(:,1:NV,ib) = asy(:,1:NV,ib)/sca(:,1:NV,ib)
   end subroutine box_optics

   ! volumes (m3) of the six optical groups and the dry volume of a particle
   subroutine vols(p, v, vd)
      integer, intent(in) :: p
      real(dp), intent(out) :: v(6), vd
      integer :: s
      v = 0
      do s = 1, nspec
         v(igrp(s)) = v(igrp(s)) + pm(s,p)/dens(s)
      end do
      vd = sum(v(1:5))
   end subroutine vols

   subroutine column(ico)
      integer, intent(in) :: ico
      integer :: h, kk, iv, cc, nl, ih
      real(dp) :: lat, a, hmax, cosz, w, dz, av, an, ad, tv
      real(dp) :: play(1,nlev+1), plev(1,nlev+2), tlay(1,nlev+1), tlev(1,nlev+2), h2o(1,nlev+1), o3(1,nlev+1)
      real(dp) :: tau(1,nlev+1,nbndsw), ssa(1,nlev+1,nbndsw), g(1,nlev+1,nbndsw)
      real(dp) :: toa(0:NV), sfc(0:NV), toas(NV), ft, fs, aod(NV), aaod(NV), vsf, nsf
      nl = nlev + 1
      h = host_of(colid(ico)); cc = cellof(1,ico)
      lat = c_lat(cc); a = area(h)
      do kk = 1, nlev
         cc = cellof(kk,ico)
         play(1,kk) = c_p(cc)/100; tlay(1,kk) = c_t(cc); h2o(1,kk) = max(c_qv(cc)*28.9644_dp/18.01528_dp, 1e-12_dp)
      end do
      cc = cellof(1,ico)
      dz = c_vol(cc)/a
      plev(1,1) = play(1,1)*exp(0.5_dp*dz*GRAV*c_rho(cc)*(1 + c_qv(cc))/c_p(cc))
      tlev(1,1) = tlay(1,1)
      do kk = 2, nlev
         plev(1,kk) = sqrt(play(1,kk-1)*play(1,kk)); tlev(1,kk) = 0.5_dp*(tlay(1,kk-1) + tlay(1,kk))
      end do
      plev(1,nlev+1) = play(1,nlev)**2/plev(1,nlev); tlev(1,nlev+1) = tlay(1,nlev)
      plev(1,nl+1) = 1.0e-5_dp; tlev(1,nl+1) = tlay(1,nlev)
      play(1,nl) = 0.5_dp*plev(1,nlev+1); tlay(1,nl) = tlay(1,nlev); h2o(1,nl) = 5.0e-6_dp*28.9644_dp/18.01528_dp
      do kk = 1, nl
         o3(1,kk) = ozone(lat*180/PI, play(1,kk))
      end do
      toa = 0; sfc = 0; toas = 0; aod = 0; aaod = 0; av = 0
      do kk = 1, nlev
         cc = cellof(kk,ico); dz = c_vol(cc)/a
         aod = aod + ext(NW,1:NV,cc)*dz
         aaod = aaod + (ext(NW,1:NV,cc) - sca(NW,1:NV,cc))*dz
         av = av + ext(NW,NV+1,cc)*dz
      end do
      ! surface albedo: ocean by zenith angle (Taylor et al. 1996), land 0.08 visible and 0.25
      ! near infrared, snow or sea ice 0.75 and 0.45
      an = -tan(lat)*tan(decl)
      hmax = acos(max(-1.0_dp, min(1.0_dp, an)))
      if (hmax > 1.0e-3_dp) then
         do ih = 1, NH
            w = 0.5_dp*hmax*(gx(ih) + 1)
            cosz = sin(lat)*sin(decl) + cos(lat)*cos(decl)*cos(w)
            if (cosz < 1.0e-4_dp) cycle
            ad = 0.5_dp*gw(ih)*hmax/PI
            if (xland(h) > 1.5_dp) then
               vsf = 0.037_dp/(1.1_dp*cosz**1.4_dp + 0.15_dp); nsf = vsf
            else
               vsf = 0.08_dp; nsf = 0.25_dp
            end if
            tv = xice(h); if (xland(h) < 1.5_dp) tv = min(1.0_dp, snow(h)/10.0_dp)
            vsf = (1 - tv)*vsf + tv*0.75_dp; nsf = (1 - tv)*nsf + tv*0.45_dp
            ! over land and sea ice the host's own (broadband) albedo if it was saved, as the host uses it
            if (albh(h) >= 0 .and. (xland(h) < 1.5_dp .or. xice(h) > 0.5_dp)) then
               vsf = albh(h); nsf = albh(h)
            end if
            tau = 0; ssa = 1; g = 0
            call rad(nl, xland(h) > 1.5_dp, tv, vsf, nsf, cosz, play, plev, tlay, tlev, h2o, o3, tau, ssa, g, ft, fs)
            toa(0) = toa(0) + ad*ft; sfc(0) = sfc(0) + ad*fs
            do iv = 1, NV
               do kk = 1, nlev
                  cc = cellof(kk,ico); dz = c_vol(cc)/a
                  tau(1,kk,:) = ext(1:nbndsw,iv,cc)*dz
                  ssa(1,kk,:) = merge(min(1.0_dp, sca(1:nbndsw,iv,cc)/max(ext(1:nbndsw,iv,cc), 1e-300_dp)), 1.0_dp, &
                                      ext(1:nbndsw,iv,cc) > 0)
                  g(1,kk,:) = asy(1:nbndsw,iv,cc)
               end do
               call rad(nl, xland(h) > 1.5_dp, tv, vsf, nsf, cosz, play, plev, tlay, tlev, h2o, o3, tau, ssa, g, ft, fs)
               toa(iv) = toa(iv) + ad*ft; sfc(iv) = sfc(iv) + ad*fs
               ! the same scattering with the absorption removed
               tau = tau*ssa; ssa = 1
               call rad(nl, xland(h) > 1.5_dp, tv, vsf, nsf, cosz, play, plev, tlay, tlev, h2o, o3, tau, ssa, g, ft, fs)
               toas(iv) = toas(iv) + ad*ft
            end do
         end do
      end if
      res(1:3,ico) = [real(colid(ico),dp), lat*180/PI, a]
      res(4+6*NV:5+6*NV,ico) = [toa(0), sfc(0)]
      do iv = 1, NV
         res(4+6*(iv-1):3+6*iv, ico) = [aod(iv), aaod(iv), av, toa(iv)-toa(0), sfc(iv)-sfc(0), toas(iv)-toa(0)]
      end do
   end subroutine column

   ! clear-sky net downward shortwave flux (W/m2) at the top of the atmosphere and the surface
   subroutine rad(nl, sea, tv, vsf, nsf, cosz, play, plev, tlay, tlev, h2o, o3, tau, ssa, g, ftoa, fsfc)
      integer, intent(in) :: nl
      logical, intent(in) :: sea
      real(dp), intent(in) :: tv, vsf, nsf, cosz, play(1,nl), plev(1,nl+1), tlay(1,nl), tlev(1,nl+1), h2o(1,nl), o3(1,nl)
      real(dp), intent(in) :: tau(1,nl,nbndsw), ssa(1,nl,nbndsw), g(1,nl,nbndsw)
      real(dp), intent(out) :: ftoa, fsfc
      real(dp) :: z3(ngptsw,1,nl), zo(ngptsw,1,nl), r10(1,nl), ec(1,nl,naerec)
      real(dp), dimension(1,nl+1) :: up, dn, upc, dnc, upn, dnn, o1, o2, o3x, o4, o5, o6, o7
      real(dp) :: one(1,nl), hr(1,nl), hrc(1,nl), alv(1), aln(1), dv(1), dn1(1)
      integer :: icld
      one = 1; icld = 0; z3 = 0; zo = 1; r10 = 10; ec = 0
      alv = vsf; aln = nsf
      dv = alv; dn1 = aln
      if (sea .and. tv < 0.5_dp) then       ! diffuse albedo of open water
         dv = (1 - tv)*0.06_dp + tv*0.75_dp; dn1 = (1 - tv)*0.06_dp + tv*0.45_dp
      end if
      call rrtmg_sw(1, nl, icld, play, plev, tlay, tlev, tlev(:,1), h2o, o3, 415e-6_dp*one, 1.9e-6_dp*one, &
         335e-9_dp*one, 0.209488_dp*one, alv, dv, aln, dn1, [cosz], 1.0_dp, 0, scon, 0, 0, 0, &
         z3, z3, zo, z3, z3, z3, z3, z3, r10, r10, r10, tau, ssa, g, ec, up, dn, hr, upc, dnc, hrc, upn, dnn, 0, &
         o1, o2, o3x, o4, o5, o6, o7, 0)
      ftoa = dnc(1,nl+1) - upc(1,nl+1)
      fsfc = dnc(1,1) - upc(1,1)
   end subroutine rad

   real(dp) function ozone(latd, p)
      real(dp), intent(in) :: latd, p
      integer :: l, m
      real(dp) :: x, y
      l = 1
      do while (l < 63 .and. ozlat(min(l+1,64)) < latd)
         l = l + 1
      end do
      x = max(0.0_dp, min(1.0_dp, (latd - ozlat(l))/(ozlat(l+1) - ozlat(l))))
      m = 1
      do while (m < 58 .and. ozp(min(m+1,59)) < p)
         m = m + 1
      end do
      y = max(0.0_dp, min(1.0_dp, (log(p) - log(ozp(m)))/(log(ozp(m+1)) - log(ozp(m)))))
      ozone = (1-x)*((1-y)*oz(m,l) + y*oz(m+1,l)) + x*((1-y)*oz(m,l+1) + y*oz(m+1,l+1))
   end function ozone

   subroutine read_ozone()
      real(dp) :: all(59,64,12), f
      integer :: uu, m1, m2
      open(newunit=uu, file='OZONE_LAT.TBL', status='old'); read(uu,*) ozlat; close(uu)
      open(newunit=uu, file='OZONE_PLEV.TBL', status='old'); read(uu,*) ozp; close(uu)
      open(newunit=uu, file='OZONE_DAT.TBL', status='old'); read(uu,*) all; close(uu)
      f = modulo(doy/30.4375_dp - 0.5_dp, 12.0_dp)
      m1 = int(f) + 1; m2 = mod(m1, 12) + 1; f = f - int(f)
      oz = (1-f)*all(:,:,m1) + f*all(:,:,m2)
   end subroutine read_ozone

   integer function chdir_c(path)
      use iso_c_binding
      character(len=*), intent(in) :: path
      interface
         integer(c_int) function c_chdir(p) bind(c, name='chdir')
            import :: c_int, c_char
            character(kind=c_char), intent(in) :: p(*)
         end function
      end interface
      chdir_c = c_chdir(path // c_null_char)
   end function

   subroutine get_t(name, a, def)
      character(len=*), intent(in) :: name
      real(dp), intent(out) :: a(:)
      real(dp), intent(in) :: def
      integer :: nd
      a = def
      if (nf90_inq_varid(nc, name, vid) /= NF90_NOERR) then
         print '(3a,f6.2)', 'note: no ', name, ' in the host file, using ', def
         return
      end if
      call ck(nf90_inquire_variable(nc, vid, ndims=nd))
      if (nd == 2) call ck(nf90_get_var(nc, vid, a, start=[1,tidx], count=[size(a),1]))
      if (nd == 1) call ck(nf90_get_var(nc, vid, a))
   end subroutine
   subroutine geti(name, a)
      character(len=*), intent(in) :: name
      integer, intent(out) :: a(:)
      call ck(nf90_inq_varid(nc, name, vid)); call ck(nf90_get_var(nc, vid, a))
   end subroutine
   subroutine getr(name, a)
      character(len=*), intent(in) :: name
      real(dp), intent(out) :: a(:)
      call ck(nf90_inq_varid(nc, name, vid)); call ck(nf90_get_var(nc, vid, a))
   end subroutine
   subroutine ck(s)
      integer, intent(in) :: s
      if (s /= NF90_NOERR) then
         print *, trim(nf90_strerror(s)); stop 1
      end if
   end subroutine
end program dre
