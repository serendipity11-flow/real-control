// Self-checking testbench for the ORFS gcd block (PyMTL GcdUnit interface).
//   req_msg = {a[15:0], b[15:0]}, valid/ready handshake in, resp_msg = gcd(a, b), valid/ready out.
// The same testbench runs on the RTL, the gate-level netlists with zero delay, and the final
// netlist with SDF delays. Every response is checked against a reference model, and one line
// per transaction (index, a, b, result, latency in cycles) goes to +log=<file>; logs of
// different models must be identical, which checks cycle accuracy as well as results.
//
// I/O timing follows the design's SDC (constraint.sdc): inputs change 0.2 x period after a
// virtual clock edge with 0.29 ns latency, and outputs are sampled 0.2 x period before the
// next such edge. With SDF delays the simulation therefore checks the same I/O windows as STA.
//
// Plusargs: +period=<ns> (default 10) +n=<random tests> +seed=<int> +log=<file> +maxerr=<stop after> +watchdog=<cycles>
// Define SDF_FILE="..." to annotate the netlist with $sdf_annotate.
`timescale 1ns/1ps
module tb;
  reg clk = 0, reset = 1, req_val = 0, resp_rdy = 0;
  reg [31:0] req_msg = 0;
  wire req_rdy, resp_val;
  wire [15:0] resp_msg;

  gcd dut (.clk(clk), .reset(reset), .req_msg(req_msg), .req_val(req_val), .req_rdy(req_rdy),
           .resp_msg(resp_msg), .resp_val(resp_val), .resp_rdy(resp_rdy));

`ifdef SDF_FILE
  initial $sdf_annotate(`SDF_FILE, dut);
`endif

  real period, t_in, t_out;
  initial begin
    if (!$value$plusargs("period=%f", period)) period = 10.0;
    t_in  = 0.29 + 0.2 * period;   // input change after the clock edge
    t_out = 0.29 + 0.8 * period;   // output sample point after the clock edge
    if (t_out >= period) begin $display("period %f too short for the SDC I/O windows", period); $finish; end
    forever begin #(period / 2.0) clk = 1; #(period / 2.0) clk = 0; end
  end

  task to_drive;  begin @(posedge clk); #(t_in); end endtask   // drive point of the next cycle
  task to_sample; begin #(t_out - t_in); end endtask           // sample point of this cycle

  function [15:0] gcd_ref(input [15:0] a, input [15:0] b);
    reg [15:0] x, y, t;
    begin
      x = a; y = b;
      while (y != 0) begin t = x % y; x = y; y = t; end
      gcd_ref = x;
    end
  endfunction

  integer seed, n_random, fd, i, errors, tests, cyc, total_cycles, max_cycles, max_err, watchdog, wait_cyc;
  reg [255:0] logname;
  reg [15:0] expected, ra, rb;
  reg done;

  // One transaction; starts and ends at a drive point.
  task run(input [15:0] a, input [15:0] b);
    begin
      req_val = 1; req_msg = {a, b};
      to_sample;
      wait_cyc = 0;
      while (req_rdy !== 1'b1) begin                     // accepted at the coming clock edge
        to_drive; to_sample; wait_cyc = wait_cyc + 1;
        if (wait_cyc > watchdog) begin
          $display("TIMEOUT test %0d: req_rdy never came (state lost)", tests);
          errors = errors + 1;
          stop_early;
        end
      end
      to_drive;
      req_val = 0; req_msg = $random(seed);              // garbage on the bus while busy
      expected = gcd_ref(a, b);
      cyc = 0; done = 0;
      while (!done) begin
        resp_rdy = ($random(seed) & 3) != 0;             // ready 3 cycles in 4: random backpressure
        to_sample;
        if (resp_val && resp_rdy) begin                  // transfer at the coming clock edge
          if (^resp_msg === 1'bx || resp_msg !== expected) begin
            errors = errors + 1;
            if (errors <= 10) $display("MISMATCH test %0d: gcd(%0d, %0d) = %0d, got %h", tests, a, b, expected, resp_msg);
          end
          $fdisplay(fd, "%0d %04h %04h %04h %0d", tests, a, b, resp_msg, cyc);
          if (errors >= max_err) stop_early;
          done = 1;
        end
        to_drive;
        resp_rdy = 0;
        cyc = cyc + 1;
        if (cyc > watchdog) begin
          $display("TIMEOUT test %0d: gcd(%0d, %0d)", tests, a, b);
          errors = errors + 1; done = 1;
          if (errors >= max_err) stop_early;
        end
      end
      tests = tests + 1;
      total_cycles = total_cycles + cyc;
      if (cyc > max_cycles) max_cycles = cyc;
    end
  endtask

  task stop_early;
    begin
      $fclose(fd);
      $display("FAIL: period %0.2f ns, stopped after %0d errors in %0d transactions", period, errors, tests + 1);
      $finish;
    end
  endtask

  initial begin
    if (!$value$plusargs("n=%d", n_random)) n_random = 2000;
    if (!$value$plusargs("maxerr=%d", max_err)) max_err = 1000000;
    if (!$value$plusargs("watchdog=%d", watchdog)) watchdog = 200000;
    if (!$value$plusargs("seed=%d", seed)) seed = 1;
    if (!$value$plusargs("log=%s", logname)) logname = "sim.log";
    fd = $fopen(logname, "w");
    errors = 0; tests = 0; total_cycles = 0; max_cycles = 0;
    #0.001;
    repeat (3) to_drive;
    reset = 0;
    to_drive;
    // corner cases
    run(0, 0);         run(0, 5);           run(5, 0);           run(1, 1);
    run(48, 18);       run(18, 48);         run(17, 13);         run(65535, 65535);
    run(65535, 65534); run(32768, 16384);   run(65535, 1);       run(1, 65535);
    run(65521, 65519); run(40000, 30000);   run(1000, 999);      run(12, 12);
    // random operands of random width, so small, large and mixed magnitudes all occur
    for (i = 0; i < n_random; i = i + 1) begin
      ra = $random(seed); rb = $random(seed);
      ra = ra >> ($random(seed) & 15);
      rb = rb >> ($random(seed) & 15);
      run(ra, rb);
    end
    // reset in the middle of a calculation, then check the block still works
    req_val = 1; req_msg = {16'd65535, 16'd1};
    to_sample;
    while (req_rdy !== 1'b1) begin to_drive; to_sample; end
    to_drive; req_val = 0;
    repeat (20) to_drive;
    reset = 1; to_drive; reset = 0; to_drive;
    run(84, 36);
    $fclose(fd);
    $display("%s: period %0.2f ns, %0d transactions, %0d errors, %0d cycles in all, longest %0d cycles",
             errors == 0 ? "PASS" : "FAIL", period, tests, errors, total_cycles, max_cycles);
    $finish;
  end
endmodule
