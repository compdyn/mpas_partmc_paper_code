! Minimal stand-ins for the MPAS framework modules that RRTMG_SW and its reader use, so
! that the host's radiation code can be built as a serial library.
module mpas_kind_types
   integer, parameter :: RKIND = selected_real_kind(12), StrKIND = 512
end module mpas_kind_types
module mpas_derived_types
   type dm_info
      integer :: my_proc_id = 0
   end type dm_info
   integer, parameter :: MPAS_LOG_CRIT = 1, MPAS_LOG_ERR = 2, MPAS_LOG_WARN = 3
end module mpas_derived_types
module mpas_dmpar
   use mpas_derived_types
   use mpas_kind_types
   integer, parameter :: IO_NODE = 0
contains
   subroutine mpas_dmpar_bcast_int(dminfo, a)
      type(dm_info), intent(in) :: dminfo
      integer, intent(inout) :: a
   end subroutine
   subroutine mpas_dmpar_bcast_real(dminfo, a)
      type(dm_info), intent(in) :: dminfo
      real(RKIND), intent(inout) :: a
   end subroutine
   subroutine mpas_dmpar_bcast_reals(dminfo, n, a)
      type(dm_info), intent(in) :: dminfo
      integer, intent(in) :: n
      real(RKIND), intent(inout) :: a(*)
   end subroutine
end module mpas_dmpar
module mpas_log
   use mpas_kind_types
contains
   subroutine mpas_log_write(msg, messageType, intArgs, realArgs)
      character(len=*), intent(in) :: msg
      integer, intent(in), optional :: messageType, intArgs(:)
      real(RKIND), intent(in), optional :: realArgs(:)
      write(0,*) trim(msg)
   end subroutine
end module mpas_log
module mpas_io_units
contains
   subroutine mpas_new_unit(u, unformatted)
      integer, intent(out) :: u
      logical, intent(in), optional :: unformatted
      u = 77   ! the caller treats a negative unit (newunit) as an error
   end subroutine
   subroutine mpas_release_unit(u)
      integer, intent(in) :: u
   end subroutine
end module mpas_io_units
module mpas_atmphys_constants
   use mpas_kind_types
   real(RKIND), parameter :: cp = 1004.5_RKIND, gravity = 9.80616_RKIND
end module mpas_atmphys_constants
module mpas_atmphys_utilities
contains
   subroutine physics_error_fatal(str)
      character(len=*), intent(in) :: str
      write(0,*) trim(str)
      stop 1
   end subroutine
end module mpas_atmphys_utilities
