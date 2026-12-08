
clc;
clear;
close all;
rng(42);
%% STEP 1: BATTERY PARAMETERS
fprintf('\n============================================\n');
fprintf('ATG-PI-DT BATTERY DIGITAL TWIN\n');
fprintf('============================================\n');
Battery_Nominal_Voltage = 48;
Battery_Capacity_Ah = 100;
Initial_SOC = 80;
Initial_Temperature = 25;
R0 = 0.05;
R1 = 0.02;
C1 = 2000;
Thermal_Capacity = 5000;
Heat_Transfer_Coefficient = 8;
Ambient_Temperature = 25;
Maximum_Charge_Current = 20;
Maximum_Discharge_Current = 30;
%% STEP 2: SIMULATION SETTINGS
Simulation_Time = 3600;
dt = 1;
Time = (0:dt:Simulation_Time)';
N = length(Time);
fprintf('Simulation Duration: %.2f hours\n',Simulation_Time/3600);
fprintf('Battery Voltage: %.2f V\n',Battery_Nominal_Voltage);
fprintf('Battery Capacity: %.2f Ah\n',Battery_Capacity_Ah);
fprintf('Initial SOC: %.2f %%\n',Initial_SOC);
%% STEP 3: SOLAR PV GENERATION
Solar_Irradiance = zeros(N,1);
for k = 1:N
    hour = Time(k)/Simulation_Time*12;
    Solar_Irradiance(k) = max(0,1000*sin(pi*hour/12));
end
PV_Rated_Power = 1000;
PV_Efficiency = 0.90;
PV_Power = PV_Rated_Power.*(Solar_Irradiance/1000).*PV_Efficiency;
%% STEP 4: BATTERY LOAD PROFILE
Load_Power = 400 + 100*sin(2*pi*Time/1200) + 50*sin(2*pi*Time/300);
Load_Power = max(Load_Power,100);
%% STEP 5: INITIALIZE BATTERY STATES
SOC = zeros(N,1);
Battery_Voltage = zeros(N,1);
Battery_Current = zeros(N,1);
Battery_Temperature = zeros(N,1);
OCV = zeros(N,1);
Polarization_Voltage = zeros(N,1);
SOC(1) = Initial_SOC;
Battery_Temperature(1) = Initial_Temperature;
Polarization_Voltage(1) = 0;
%% STEP 6: BATTERY DIGITAL TWIN SIMULATION
for k = 1:N-1
    OCV(k) = 42 + 12*(SOC(k)/100);
    Net_Power = Load_Power(k) - PV_Power(k);
    Estimated_Current = Net_Power/max(OCV(k),1);
    Battery_Current(k) = min(max(Estimated_Current,-Maximum_Charge_Current),Maximum_Discharge_Current);
    Polarization_Voltage(k+1) = Polarization_Voltage(k) + dt*(R1*Battery_Current(k)-Polarization_Voltage(k))/(R1*C1);
    Battery_Voltage(k) = OCV(k)-Battery_Current(k)*R0-Polarization_Voltage(k);
    SOC(k+1) = SOC(k)-(Battery_Current(k)*dt/(3600*Battery_Capacity_Ah))*100;
    SOC(k+1) = min(max(SOC(k+1),0),100);
    Heat_Generation = Battery_Current(k)^2*R0 + Polarization_Voltage(k)^2/R1;
    Cooling = Heat_Transfer_Coefficient*(Battery_Temperature(k)-Ambient_Temperature);
    Battery_Temperature(k+1) = Battery_Temperature(k)+dt*(Heat_Generation-Cooling)/Thermal_Capacity;
end
OCV(N) = 42+12*(SOC(N)/100);
Battery_Current(N) = Battery_Current(N-1);
Battery_Voltage(N) = OCV(N)-Battery_Current(N)*R0-Polarization_Voltage(N);
%% STEP 7: BATTERY STATE PREDICTION
Predicted_SOC = SOC;
Predicted_Voltage = Battery_Voltage;
Predicted_Temperature = Battery_Temperature;
Predicted_Current = Battery_Current;
%% STEP 8: ENERGY MANAGEMENT ANALYSIS
Solar_Energy_Wh = trapz(Time,PV_Power)/3600;
Load_Energy_Wh = trapz(Time,Load_Power)/3600;
Battery_Charge_Energy_Wh = trapz(Time,max(-Battery_Current,0).*Battery_Voltage)/3600;
Battery_Discharge_Energy_Wh = trapz(Time,max(Battery_Current,0).*Battery_Voltage)/3600;
%% STEP 9: GENERATE DIGITAL TWIN OUTPUT TABLE
ATG_PIDT_Output = table(Time,Predicted_SOC,Predicted_Voltage,Predicted_Current,Predicted_Temperature,Solar_Irradiance,PV_Power,Load_Power,'VariableNames',{'Time_s','Predicted_SOC','Predicted_Voltage','Predicted_Current','Predicted_Temperature','Solar_Irradiance','PV_Power','Load_Power'});
%% STEP 10: DISPLAY SIMULATION RESULTS
fprintf('\n============================================\n');
fprintf('BATTERY DIGITAL TWIN RESULTS\n');
fprintf('============================================\n');
fprintf('Initial SOC: %.2f %%\n',SOC(1));
fprintf('Final SOC: %.2f %%\n',SOC(end));
fprintf('Initial Voltage: %.2f V\n',Battery_Voltage(1));
fprintf('Final Voltage: %.2f V\n',Battery_Voltage(end));
fprintf('Minimum Voltage: %.2f V\n',min(Battery_Voltage));
fprintf('Maximum Voltage: %.2f V\n',max(Battery_Voltage));
fprintf('Initial Temperature: %.2f C\n',Battery_Temperature(1));
fprintf('Final Temperature: %.2f C\n',Battery_Temperature(end));
fprintf('Maximum Temperature: %.2f C\n',max(Battery_Temperature));
fprintf('Maximum PV Power: %.2f W\n',max(PV_Power));
fprintf('Solar Energy: %.2f Wh\n',Solar_Energy_Wh);
fprintf('Load Energy: %.2f Wh\n',Load_Energy_Wh);
fprintf('Battery Charging Energy: %.2f Wh\n',Battery_Charge_Energy_Wh);
fprintf('Battery Discharging Energy: %.2f Wh\n',Battery_Discharge_Energy_Wh);
%% STEP 11: DISPLAY FIRST 10 RECORDS
fprintf('\n============================================\n');
fprintf('DIGITAL TWIN OUTPUT - FIRST 10 RECORDS\n');
fprintf('============================================\n');
disp(ATG_PIDT_Output(1:10,:));
%% STEP 12: PLOT BATTERY SOC
figure('Name','Battery SOC','Color','w');
plot(Time/60,Predicted_SOC,'b','LineWidth',2);
xlabel('Time (Minutes)');
ylabel('State of Charge (%)');
title('Predicted Battery SOC');
grid on;
set(gca,'FontName','Times New Roman','FontSize',12,'FontWeight','bold');
%% STEP 13: PLOT BATTERY VOLTAGE
figure('Name','Battery Voltage','Color','w');
plot(Time/60,Predicted_Voltage,'r','LineWidth',2);
xlabel('Time (Minutes)');
ylabel('Voltage (V)');
title('Predicted Battery Voltage');
grid on;
set(gca,'FontName','Times New Roman','FontSize',12,'FontWeight','bold');
%% STEP 14: PLOT BATTERY TEMPERATURE
figure('Name','Battery Temperature','Color','w');
plot(Time/60,Predicted_Temperature,'m','LineWidth',2);
xlabel('Time (Minutes)');
ylabel('Temperature (C)');
title('Predicted Battery Temperature');
grid on;
set(gca,'FontName','Times New Roman','FontSize',12,'FontWeight','bold');
%% STEP 15: PLOT SOLAR PV GENERATION
figure('Name','Solar PV Generation','Color','w');
plot(Time/60,PV_Power,'Color',[0.85 0.55 0.1],'LineWidth',2);
xlabel('Time (Minutes)');
ylabel('PV Power (W)');
title('Solar PV Power Generation');
grid on;
set(gca,'FontName','Times New Roman','FontSize',12,'FontWeight','bold');
%% STEP 16: PLOT BATTERY CURRENT
figure('Name','Battery Current','Color','w');
plot(Time/60,Predicted_Current,'k','LineWidth',2);
xlabel('Time (Minutes)');
ylabel('Current (A)');
title('Battery Charging and Discharging Current');
grid on;
set(gca,'FontName','Times New Roman','FontSize',12,'FontWeight','bold');
fprintf('\n============================================\n');
fprintf('STEP 3 MATLAB SIMULATION COMPLETED\n');
fprintf('============================================\n');

%% STEP 17: EXPORT COMPLETE DIGITAL TWIN OUTPUT
fprintf('\n============================================\n');
fprintf('EXPORTING DIGITAL TWIN RESULTS\n');
fprintf('============================================\n');
% Export complete simulation output to CSV
writetable(ATG_PIDT_Output,'ATG_PIDT_Output.csv');
fprintf('CSV File Exported Successfully!\n');
% Export complete simulation output to Excel
writetable(ATG_PIDT_Output,'ATG_PIDT_Output.xlsx');
fprintf('Excel File Exported Successfully!\n');
% Export all important MATLAB variables
save('ATG_PIDT_Complete_Results.mat','ATG_PIDT_Output','Time','SOC','Battery_Voltage','Battery_Current','Battery_Temperature','Predicted_SOC','Predicted_Voltage','Predicted_Current','Predicted_Temperature','Solar_Irradiance','PV_Power','Load_Power','Solar_Energy_Wh','Load_Energy_Wh','Battery_Charge_Energy_Wh','Battery_Discharge_Energy_Wh');
fprintf('MAT File Exported Successfully!\n');
% Display export location
fprintf('\nExport Location:\n%s\n',pwd);
fprintf('\nTotal Exported Records: %d\n',height(ATG_PIDT_Output));
fprintf('Total Exported Columns: %d\n',width(ATG_PIDT_Output));
fprintf('\n============================================\n');
fprintf('ALL DIGITAL TWIN OUTPUTS EXPORTED SUCCESSFULLY\n');
fprintf('============================================\n');
