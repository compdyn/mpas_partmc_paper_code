! Check mie_cs against published and independently computed values and against its own limits.
program mie_test
   use mie_coated
   implicit none
   real(dp) :: qe, qs, g, qe2, qs2, g2, pi = acos(-1.0_dp)
   call mie_cs(0.0_dp, 2*pi*0.525_dp/0.6328_dp, (1.0_dp,0.0_dp), (1.55_dp,0.0_dp), qe, qs, g)
   print '(a,3f10.6,a)', 'B&H BHMIE example   ', qe, qs, g, '  published Qext = Qsca = 3.10543'
   call mie_cs(0.0_dp, 10.0_dp, (1.0_dp,0.0_dp), (1.5_dp,1.0_dp), qe, qs, g)
   print '(a,3f10.6,a)', 'x=10, m=1.5+1i      ', qe, qs, g, '  independent (scipy) 2.417295 1.346958 0.834695'
   call mie_cs(2*pi*0.171_dp/3, 2*pi*6.265_dp/3, (1.59_dp,0.66_dp), (1.409_dp,0.1747_dp), qe, qs, g)
   print '(a,3f10.6,a)', 'B&H BHCOAT example  ', qe, qs, g, '  published Qext 2.32803, Qsca 1.14341'
   call mie_cs(1.3_dp, 4.0_dp, (1.5_dp,0.1_dp), (1.5_dp,0.1_dp), qe, qs, g)
   call mie_cs(0.0_dp, 4.0_dp, (1.5_dp,0.1_dp), (1.5_dp,0.1_dp), qe2, qs2, g2)
   print '(a,3es10.2)', 'core = shell index, rel diff   ', qe/qe2-1, qs/qs2-1, g/g2-1
   call mie_cs(3.999999_dp, 4.0_dp, (1.95_dp,0.79_dp), (1.5_dp,0.0_dp), qe, qs, g)
   call mie_cs(0.0_dp, 4.0_dp, (1.0_dp,0.0_dp), (1.95_dp,0.79_dp), qe2, qs2, g2)
   print '(a,3es10.2)', 'core fills the shell, rel diff ', qe/qe2-1, qs/qs2-1, g/g2-1
   call mie_cs(0.001_dp, 4.0_dp, (1.95_dp,0.79_dp), (1.5_dp,0.0_dp), qe, qs, g)
   call mie_cs(0.0_dp, 4.0_dp, (1.0_dp,0.0_dp), (1.5_dp,0.0_dp), qe2, qs2, g2)
   print '(a,3es10.2)', 'tiny core, rel diff            ', qe/qe2-1, qs/qs2-1, g/g2-1
   call mie_cs(0.0005_dp, 0.001_dp, (1.95_dp,0.79_dp), (1.5_dp,0.0_dp), qe, qs, g)
   print '(a,3es12.4)', 'Rayleigh size coated           ', qe, qs, g
   call mie_cs(20.0_dp, 200.0_dp, (1.95_dp,0.79_dp), (1.5_dp,0.01_dp), qe, qs, g)
   print '(a,3f10.5)', 'large coated (Qext near 2)     ', qe, qs, g
end program
