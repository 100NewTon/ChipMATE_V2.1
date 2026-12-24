
module RefModule (
  input clk,
  input j,
  input k,
  output reg Q
);

  always @(posedge clk)
    Q <= ~j&~k&~Q | j&~k | j&k&Q;

endmodule

