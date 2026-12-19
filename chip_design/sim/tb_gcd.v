// Self-checking testbench for the ORFS gcd block (PyMTL GcdUnit interface).
//   req_msg = {a[15:0], b[15:0]}, valid/ready handshake in, resp_msg = gcd(a, b), valid/ready out.
// The same testbench runs on the RTL, the synthesized netlist and the final routed netlist.
// Every response is checked against a reference model. One line per transaction
// (index, a, b, result, cycles) goes to +log=<file>; the RTL and gate-level logs must be
// identical, which checks cycle accuracy as well as the results.
// Plusargs: +n=<random tests> +seed=<int> +log=<file>
`timescale 1ns/1ps
module tb;
  reg clk = 0, reset = 1, req_val = 0, resp_rdy = 0;
  reg [31:0] req_msg = 0;
  wire req_rdy, resp_val;
  wire [15:0] resp_msg;

  gcd dut (.clk(clk), .reset(reset), .req_msg(req_msg), .req_val(req_val), .req_rdy(req_rdy),
           .resp_msg(resp_msg), .resp_val(resp_val), .resp_rdy(resp_rdy));

  always #5 clk = ~clk;

  function [15:0] gcd_ref(input [15:0] a, input [15:0] b);
    reg [15:0] x, y, t;
    begin
      x = a; y = b;
      while (y != 0) begin t = x % y; x = y; y = t; end
      gcd_ref = x;
    end
  endfunction

  integer seed, n_random, fd, i, errors, tests, cyc, total_cycles, max_cycles;
  reg [255:0] logname;
  reg [15:0] expected;
  reg done;

  // One transaction. Called and returns at a negative clock edge; inputs change only at negedges.
  task run(input [15:0] a, input [15:0] b);
    begin
      while (!req_rdy) @(negedge clk);
      req_val = 1; req_msg = {a, b};
      @(negedge clk);                       // the posedge in between accepted the request
      req_val = 0; req_msg = $random(seed); // garbage on the bus while busy
      expected = gcd_ref(a, b);
      cyc = 0; done = 0;
      while (!done) begin
        resp_rdy = ($random(seed) & 3) != 0;  // ready 3 cycles in 4: random backpressure
        #1;
        if (resp_val && resp_rdy) begin       // transfer happens at the coming posedge
          if (^resp_msg === 1'bx || resp_msg !== expected) begin
            errors = errors + 1;
            if (errors <= 10) $display("MISMATCH test %0d: gcd(%0d, %0d) = %0d, got %h", tests, a, b, expected, resp_msg);
          end
          $fdisplay(fd, "%0d %04h %04h %04h %0d", tests, a, b, resp_msg, cyc);
          done = 1;
        end
        @(negedge clk);
        cyc = cyc + 1;
        if (cyc > 200000) begin
          $display("TIMEOUT test %0d: gcd(%0d, %0d)", tests, a, b);
          errors = errors + 1; done = 1;
        end
      end
      resp_rdy = 0;
      tests = tests + 1;
      total_cycles = total_cycles + cyc;
      if (cyc > max_cycles) max_cycles = cyc;
    end
  endtask

  reg [15:0] ra, rb;
  initial begin
    if (!$value$plusargs("n=%d", n_random)) n_random = 2000;
    if (!$value$plusargs("seed=%d", seed)) seed = 1;
    if (!$value$plusargs("log=%s", logname)) logname = "sim.log";
    fd = $fopen(logname, "w");
    errors = 0; tests = 0; total_cycles = 0; max_cycles = 0;
    repeat (3) @(negedge clk);
    reset = 0;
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
    while (!req_rdy) @(negedge clk);
    req_val = 1; req_msg = {16'd65535, 16'd1};
    @(negedge clk); req_val = 0;
    repeat (20) @(negedge clk);
    reset = 1; @(negedge clk); reset = 0;
    run(84, 36);
    $fclose(fd);
    $display("%s: %0d transactions, %0d errors, %0d cycles in all, longest %0d cycles",
             errors == 0 ? "PASS" : "FAIL", tests, errors, total_cycles, max_cycles);
    $finish;
  end
endmodule
