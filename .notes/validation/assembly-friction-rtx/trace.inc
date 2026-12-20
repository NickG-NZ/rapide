    static std::ofstream trace("trace.csv");
    if (trace.tellp() == 0) {
      trace << "model,landing,k,world,slot,body,x,y,z,px,py,pz,iterations\n"
            << std::setprecision(17);
    }
    std::vector<gpu::DeviceContact> points(8 * input.capacity);
    if (cudaMemcpy(points.data(), input.contacts, points.size() * sizeof(points[0]),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
      throw std::runtime_error("Cannot copy contacts");
    }
    int index = 0;
    for (const auto &r : profile.contact_reports()) {
      int world = index++;
      if (world < 8) {
        for (int slot = 0; slot < r.contacts; ++slot) {
          const auto &pt = points[world * input.capacity + slot];
          const double *p = r.impulses + r.rows - 3 * (r.contacts - slot);
          trace << name << ',' << landing << ',' << k << ',' << world << ','
                << slot << ',' << pt.b << ',' << pt.point.x << ',' << pt.point.y
                << ',' << pt.point.z << ',' << p[1] << ',' << p[2] << ','
                << p[0] << ',' << r.iterations << '\n';
        }
      }
